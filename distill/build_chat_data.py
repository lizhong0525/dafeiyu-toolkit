#!/usr/bin/env python3
"""Build a chat-only SFT set from the session pairs.

The previous run mixed project work with conversation, so the fine-tune learned
to answer task plumbing instead of talking. This keeps only exchanges that read
like talking to a person: Chinese prose on both sides, no code fences, no
numbered procedures, no paths or shell commands, and no pure acknowledgements.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import argparse

parser = argparse.ArgumentParser(description="从对话对里筛出闲聊数据")
parser.add_argument("--src", default="data/sft.jsonl", help="extract_sessions.py 产出的 sft.jsonl")
parser.add_argument("--out-dir", default="data", help="输出目录")
parser.add_argument("--samples", default="chat-samples.json", help="抽样检查文件")
args = parser.parse_args()

SRC = Path(args.src).expanduser().resolve()
OUT_DIR = Path(args.out_dir).expanduser().resolve()
OUT_TRAIN = OUT_DIR / "chat-train.jsonl"
OUT_VAL = OUT_DIR / "chat-val.jsonl"
SAMPLES = Path(args.samples).expanduser().resolve()

CJK = re.compile(r"[\u4e00-\u9fff]")
FENCE = re.compile(r"```")
PATHY = re.compile(r"[A-Za-z]:\\|/[\w.\-]+/|\\\\")
SHELLY = re.compile(
    r"(?:^|[^A-Za-z])(git|npm|pnpm|pip|python|conda|powershell|curl|docker|ollama|ssh)(?:[^A-Za-z]|$)",
    re.I,
)
TASKY = re.compile(
    r"优化|实现|支持|开工|需求|代码|页面|接口|流程|部署|配置|改一下|加一个|帮我做|"
    r"提交|合并|分支|重构|排期|验收"
)
CHATTY = re.compile(r"[？?]\s*$|吗|呢|吧|啊|呀|嘛|呗|聊聊|说说|觉得|心情|烦|累|无聊|开心")
WORK = re.compile(
    r"技能|端口|报错|日志|脚本|训练|数据集|模型|服务器|作业|接口|部署|提交|合并|分支|"
    r"VPN|HPC|GPU|显存|token|API|数据库|配置|参数"
)
TASK_ACK = re.compile(r"^(收到|明白|好的|了解|已[经经]?|OK)[，,。!！]?\s*$")
LISTY = re.compile(r"^\s*(?:\d+[.、)]|[-*•])\s", re.M)


def good_pair(user: str, answer: str) -> tuple[bool, str]:
    if not (8 <= len(user) <= 300):
        return False, "user_len"
    if not (30 <= len(answer) <= 1500):
        return False, "answer_len"
    if not CJK.search(user) or not CJK.search(answer):
        return False, "no_cjk"
    if FENCE.search(user) or FENCE.search(answer):
        return False, "code_fence"
    if PATHY.search(user) or SHELLY.search(user):
        return False, "machine_talk"
    if WORK.search(user):
        return False, "work_topic"
    if TASKY.search(user):
        return False, "tasky"
    if not CHATTY.search(user):
        return False, "not_chatty"
    if LISTY.search(answer):
        return False, "procedural"
    if TASK_ACK.match(answer):
        return False, "task_ack"
    # Chat answers are prose: require a sentence-ending and some length.
    if answer.count("。") + answer.count("！") + answer.count("？") < 1 and len(answer) < 60:
        return False, "not_prose"
    return True, "ok"


def main() -> int:
    rows = [json.loads(line) for line in SRC.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept, dropped = [], {}
    for row in rows:
        user = row["messages"][0]["content"].strip()
        answer = row["messages"][1]["content"].strip()
        ok, reason = good_pair(user, answer)
        if ok:
            kept.append({"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]})
        else:
            dropped[reason] = dropped.get(reason, 0) + 1

    # Deduplicate on the opening of the user turn: many sessions repeat prompts.
    seen, unique = set(), []
    for row in kept:
        key = row["messages"][0]["content"][:24]
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)

    split = max(1, len(unique) // 15)
    val, train = unique[:split], unique[split:]
    OUT_TRAIN.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train), encoding="utf-8")
    OUT_VAL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val), encoding="utf-8")
    SAMPLES.write_text(json.dumps(train[:6], ensure_ascii=False, indent=2), encoding="utf-8")

    stats = {
        "source": len(rows),
        "kept": len(kept),
        "unique": len(unique),
        "train": len(train),
        "val": len(val),
        "dropped": dict(sorted(dropped.items(), key=lambda kv: -kv[1])),
        "avg_user_chars": round(sum(len(r["messages"][0]["content"]) for r in train) / max(1, len(train))),
        "avg_answer_chars": round(sum(len(r["messages"][1]["content"]) for r in train) / max(1, len(train))),
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
