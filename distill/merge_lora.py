#!/usr/bin/env python3
"""Merge the trained LoRA adapter into a standalone fp16 checkpoint.

Ollama imports a plain Hugging Face directory, so the adapter has to be folded
back into the base weights first. Runs on CPU in bf16 to keep the 8 GB GPU free.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter", default="out/lora")
    parser.add_argument("--out", default="out/merged")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cpu"
    )
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out), safe_serialization=True)
    tokenizer.save_pretrained(str(out))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"merged -> {out} ({round(size / 1024 / 1024)} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
