#!/usr/bin/env python3
"""QLoRA fine-tune Qwen3-4B-Instruct on this machine's DSH conversation pairs.

Deliberately avoids trl's moving SFT API: a plain transformers Trainer over
pre-tokenized chat templates is enough for ~1.3k pairs and is far less likely
to break between library versions. The user prompt tokens are masked so the
loss only trains the assistant completion.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datasets import Dataset


def chat_ids(tokenizer, messages, add_generation_prompt: bool) -> list[int]:
    """Apply the Qwen chat template and return a flat token-id list.

    transformers 5 returns a BatchEncoding from ``apply_chat_template`` even for
    a single conversation, so unwrap that instead of assuming a list of ints.
    """
    attempts = [
        {"enable_thinking": False},
        {},
    ]
    result = None
    for extra in attempts:
        try:
            result = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=add_generation_prompt, **extra
            )
            break
        except TypeError:
            continue
    if result is None:
        raise RuntimeError("chat template 调用失败")

    if isinstance(result, dict) or hasattr(result, "keys"):
        result = result["input_ids"]
    if hasattr(result, "tolist"):
        result = result.tolist()
    if result and isinstance(result[0], list):
        result = result[0]
    return [int(token) for token in result]


def load_pairs(path: Path, tokenizer, max_len: int, system: str | None = None) -> "Dataset":
    rows = []
    skipped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record["messages"]
        user = messages[0]["content"]
        answer = messages[1]["content"]
        prefix = [{"role": "system", "content": system}] if system else []
        prompt_ids = chat_ids(tokenizer, prefix + [{"role": "user", "content": user}], True)
        full_ids = chat_ids(
            tokenizer,
            prefix + [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
            False,
        )
        if len(full_ids) > max_len:
            skipped += 1
            continue
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        if len(labels) != len(full_ids):
            skipped += 1
            continue
        rows.append({"ids": full_ids, "target": labels})
    print(f"loaded {len(rows)} examples, skipped {skipped}", flush=True)
    return Dataset.from_list(rows)


class CausalCollator:
    """Right-pad token ids and mask padding out of the loss."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        width = max(len(row["ids"]) for row in features)
        input_ids, labels, attention = [], [], []
        for row in features:
            pad = width - len(row["ids"])
            input_ids.append(row["ids"] + [self.pad_token_id] * pad)
            labels.append(row["target"] + [-100] * pad)
            attention.append([1] * len(row["ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--train", default="data/sft.jsonl")
    parser.add_argument("--val", default="data/val.jsonl")
    parser.add_argument("--out", default="out/lora")
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--quant", choices=["4bit", "none"], default="4bit")
    parser.add_argument("--system-file", default=None)
    args = parser.parse_args()

    import torch
    from datasets import Dataset  # noqa: F401  (used by load_pairs)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    torch.backends.cuda.matmul.allow_tf32 = True
    print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0), flush=True)
    print("capability", torch.cuda.get_device_capability(0), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"trust_remote_code": True, "dtype": torch.bfloat16}
    if args.quant == "4bit":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model_kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.base, **model_kwargs)
    model.config.use_cache = False
    if args.quant == "4bit":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    system = None
    if args.system_file:
        system_path = Path(args.system_file)
        if system_path.exists():
            system = system_path.read_text(encoding="utf-8").strip()
    print(f"system_prompt_chars {len(system or '')}", flush=True)
    train_ds = load_pairs(Path(args.train), tokenizer, args.max_len, system)
    val_ds = load_pairs(Path(args.val), tokenizer, args.max_len, system)

    training = TrainingArguments(
        output_dir=str(Path(args.out).with_name("checkpoints")),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        lr_scheduler_type="cosine",
        warmup_steps=8,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if args.quant == "4bit" else "adamw_torch",
        report_to=[],
        dataloader_num_workers=0,
        remove_unused_columns=False,
        save_total_limit=2,
        seed=17,
    )

    collator = CausalCollator(tokenizer.pad_token_id)
    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    started = time.time()
    trainer.train()
    elapsed = round(time.time() - started, 1)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    metrics = trainer.evaluate()
    summary = {
        "elapsed_s": elapsed,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "epochs": args.epochs,
        "max_len": args.max_len,
        "quant": args.quant,
        "base": args.base,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024),
        "eval": {k: round(v, 5) if isinstance(v, float) else v for k, v in metrics.items()},
        "log_history": trainer.state.log_history,
    }
    Path(args.out, "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in ("elapsed_s", "peak_vram_mb", "eval")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

