#!/usr/bin/env python3
"""Build the 大肥鱼 persona Modelfile for Ollama.

The system prompt carries the persona; the MESSAGE pairs are few-shot turns
lifted from this machine's own DSH session logs so the local model mimics the
user's assistant rather than a generic instruct model. Pairs are sampled for
diversity (no two share the same first 6 characters), kept short, and stripped
of code fences so the few-shot block cannot teach the model to dump code.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import argparse

HERE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description="生成大肥鱼人格 Modelfile")
parser.add_argument("--base", default=os.environ.get("DAFEIYU_BASE", "qwen3:4b-instruct-2507-q4_K_M"), help="基座模型名或 GGUF 路径")
parser.add_argument("--out", default="Modelfile.dafeiyu", help="输出 Modelfile")
parser.add_argument("--system", default=str(HERE / "persona-system.txt"), help="人格提示词文件")
parser.add_argument("--shots", default=str(HERE / "chat-fewshots.json"), help="few-shot 对话 JSON")
args = parser.parse_args()

OUT = Path(args.out).expanduser().resolve()
BASE = args.base
SYSTEM_FILE = Path(args.system).expanduser().resolve()
SHOTS_FILE = Path(args.shots).expanduser().resolve()
DISTILL = Path(".")

SYSTEM = (
    SYSTEM_FILE.read_text(encoding="utf-8").strip()
    if SYSTEM_FILE.exists()
    else "你是「大肥鱼」，一只住在用户电脑里的鲸鱼娘助手。中文短句，先给结论，不奉承，不编造事实。"
)


def clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"```.*?```", "（代码略）", text, flags=re.S)
    text = re.sub(r"\s+", " ", text)
    return text


def escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def pick(pairs: list[dict], count: int = 4) -> list[dict]:
    chosen: list[dict] = []
    seen_prefix: set[str] = set()
    # Machine-specific few-shot turns get parroted verbatim (a disk-size answer
    # once leaked "5G以内的小项目放F盘" into an unrelated reply), so keep only
    # generic exchanges as tone references.
    machine = re.compile(r"[盘]|:\\|端口|QQ|127\.|\.bat|\.exe|\.ps1|\.py\b|pip |python |topgreen|localhost|\d")
    # Digits are excluded too: any concrete number in the examples gets reused
    # as a fact in unrelated answers ("100 多队卡 45-46" once showed up in a
    # reply about praising the user). Style survives without them.
    for pair in pairs:
        user = clean(pair["user"])
        answer = clean(pair["assistant"])
        if not (20 <= len(user) <= 120 and 40 <= len(answer) <= 320):
            continue
        if "（代码略）" in answer or "<" in user or "http" in user:
            continue
        if machine.search(user) or machine.search(answer):
            continue
        key = user[:6]
        if key in seen_prefix:
            continue
        seen_prefix.add(key)
        chosen.append({"user": user, "assistant": answer})
        if len(chosen) >= count:
            break
    return chosen


def main() -> int:
    # Hand-written chat exemplars beat harvested work logs for a conversational
    # model: the corpus is project talk, and its jargon leaks into small talk.
    chat_file = SHOTS_FILE
    if chat_file.exists():
        shots = json.loads(chat_file.read_text(encoding="utf-8"))
    else:
        source = DISTILL / "fewshots.json"
        pairs = json.loads(source.read_text(encoding="utf-8")) if source.exists() else []
        shots = pick(pairs)
    lines = [f"FROM {BASE}", "", 'PARAMETER temperature 0.75', 'PARAMETER top_p 0.9',
             'PARAMETER repeat_penalty 1.1', "PARAMETER num_ctx 8192", "PARAMETER num_predict 1024", "",
             'SYSTEM """' + SYSTEM + '"""']
    for shot in shots:
        lines.append(f'MESSAGE user "{escape(shot["user"])}"')
        lines.append(f'MESSAGE assistant "{escape(shot["assistant"])}"')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT.parent / "fewshots-used.json").write_text(
        json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {OUT} with {len(shots)} few-shot pairs")
    for shot in shots:
        print(f"  u: {shot['user'][:50]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
