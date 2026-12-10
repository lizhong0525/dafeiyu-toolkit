#!/usr/bin/env python3
"""Extract supervised fine-tuning pairs from this machine's DSH session logs.

A session log is a zstd-compressed JSONL event stream. Each ``user/message``
event carries text blocks; the assistant reply is the next
``assistant/message`` event whose content holds text blocks. Only the user's
request text and the assistant's final answer text are kept: reasoning blocks,
tool calls, tool results, injected system reminders and the harness skill
catalog are discarded, because they are harness context rather than chatbot
behaviour.

Outputs (all local, never uploaded):
  data/sft.jsonl   one {"messages": [...]} record per line
  data/val.jsonl   held-out slice
  stats.json       extraction counters and secret-scrub hits
  fewshots.json    short, clean pairs for the persona Modelfile
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import argparse

parser = argparse.ArgumentParser(description="从 DSH 会话日志抽对话对")
parser.add_argument("--sessions", default=str(Path.home() / ".dsh" / "sessions"), help="会话日志根目录")
parser.add_argument("--out", default=".", help="输出目录")
parser.add_argument("--zstd", default=shutil.which("zstd") or "zstd", help="zstd 可执行文件")
args = parser.parse_args()

SESSIONS = Path(args.sessions).expanduser().resolve()
OUT = Path(args.out).expanduser().resolve()
ZSTD = args.zstd

MAX_USER = 4000
MAX_ASSISTANT = 6000
MIN_TEXT = 15

SCRUB = [
    (re.compile(r"sk-[A-Za-z0-9_\-]{16,}"), "<redacted-key>"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "<redacted-token>"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{20,}"), "Bearer <redacted>"),
    (re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"), "<redacted-slack>"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "<phone>"),
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "<id-card>"),
]

INJECTED = re.compile(r"<(system-reminder|available_skills|runtime_context|agent_context)")

# Harness-injected "user" turns are not chat: they are runtime notices, tool
# outcomes and time context. Training on them teaches the model to answer
# machinery instead of people.
INJECTED_PREFIXES = (
    "Time sampled while preparing",
    "Elapsed since the",
    "background job ",
    "Repeated tool call detected",
    "The available skill catalog changed",
    "A skill is a reusable set",
    "You are an AI agent powered by",
    "Approval prompts are disabled",
    "Tokens prefixed with @",
    "The user changed the approval policy",
    "Current working directory:",
    "Current DeepSeek Harness implementation checkout",
)
CJK = re.compile(r"[\u4e00-\u9fff]")


def is_injected(text: str) -> bool:
    head = text.lstrip()
    return any(head.startswith(prefix) for prefix in INJECTED_PREFIXES)


def scrub(text: str) -> tuple[str, int]:
    hits = 0
    for pattern, replacement in SCRUB:
        text, count = pattern.subn(replacement, text)
        hits += count
    return text, hits


def events(path: Path):
    proc = subprocess.run(
        [ZSTD, "-dc", str(path)], capture_output=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace")[:200])
    for line in proc.stdout.split(b"\n"):
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def text_of(blocks, kinds=("text",)) -> str:
    parts = []
    if not isinstance(blocks, list):
        return ""
    for block in blocks:
        if isinstance(block, dict) and block.get("type") in kinds:
            value = block.get("text")
            if isinstance(value, str):
                parts.append(value.strip())
    return "\n".join(p for p in parts if p)


def main() -> int:
    files = sorted(SESSIONS.rglob("session*.jsonl.zstd")) + sorted(SESSIONS.rglob("session*.jsonl"))
    (OUT / "data").mkdir(parents=True, exist_ok=True)

    stats = {
        "files": len(files),
        "files_failed": 0,
        "user_messages": 0,
        "assistant_messages": 0,
        "pairs": 0,
        "dropped_injected": 0,
        "dropped_short": 0,
        "dropped_long": 0,
        "dropped_no_answer": 0,
        "scrub_hits": 0,
    }
    seen: set[str] = set()
    records: list[dict] = []
    fewshots: list[dict] = []

    for index, path in enumerate(files):
        try:
            stream = list(events(path))
        except Exception:
            stats["files_failed"] += 1
            continue
        if index % 50 == 0:
            print(f"[{index}/{len(files)}] pairs={stats['pairs']}", flush=True)
        pending_user: str | None = None
        for event in stream:
            kind = event.get("type")
            data = event.get("data") or {}
            if kind == "user/message":
                stats["user_messages"] += 1
                pending_user = text_of(data.get("content"))
                continue
            if kind != "assistant/message":
                continue
            stats["assistant_messages"] += 1
            if pending_user is None:
                continue
            answer = text_of((data.get("message") or {}).get("content"))
            user = pending_user
            pending_user = None
            if not answer:
                stats["dropped_no_answer"] += 1
                continue
            if INJECTED.search(user) or INJECTED.search(answer):
                stats["dropped_injected"] += 1
                continue
            if is_injected(user):
                stats["dropped_injected"] += 1
                continue
            # Keep Chinese-dominant exchanges, or long answers that are code-heavy
            # deliverables; drop short English fragments of aborted tool loops.
            if not CJK.search(answer) and len(answer) < 400:
                stats["dropped_injected"] += 1
                continue
            if not CJK.search(user) and not CJK.search(answer):
                stats["dropped_injected"] += 1
                continue
            if len(user) < MIN_TEXT:
                stats["dropped_short"] += 1
                continue
            if len(user) > MAX_USER:
                stats["dropped_long"] += 1
                continue
            if len(answer) > MAX_ASSISTANT:
                stats["dropped_long"] += 1
                continue
            user, h1 = scrub(user)
            answer, h2 = scrub(answer)
            stats["scrub_hits"] += h1 + h2
            digest = hashlib.sha1((user + "\x00" + answer).encode("utf-8")).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            record = {
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": answer},
                ]
            }
            records.append(record)
            stats["pairs"] += 1
            if 40 <= len(user) <= 160 and 60 <= len(answer) <= 500 and len(fewshots) < 200:
                fewshots.append({"user": user, "assistant": answer})

    records.sort(key=lambda r: hashlib.sha1(r["messages"][0]["content"].encode()).hexdigest())
    split = max(1, len(records) // 20)
    val, train = records[:split], records[split:]
    for name, rows in (("sft.jsonl", train), ("val.jsonl", val)):
        with (OUT / "data" / name).open("w", encoding="utf-8") as handle:
            for record in rows:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (OUT / "fewshots.json").write_text(json.dumps(fewshots, ensure_ascii=False, indent=1), encoding="utf-8")
    stats["train"] = len(train)
    stats["val"] = len(val)
    stats["fewshot_candidates"] = len(fewshots)
    stats["train_chars"] = sum(len(r["messages"][0]["content"]) + len(r["messages"][1]["content"]) for r in train)
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
