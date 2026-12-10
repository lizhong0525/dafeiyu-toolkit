#!/usr/bin/env python3
"""Remove only the skills this install created, leaving pre-existing ones alone."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import argparse

parser = argparse.ArgumentParser(description="只删除 install-skills.py 装进去的技能")
parser.add_argument("--report", default="skills-install-report.json", help="安装清单")
parser.add_argument("--target", default=str(Path.home() / ".dsh" / "skills"), help="DSH 技能根目录")
args = parser.parse_args()

REPORT = Path(args.report).expanduser().resolve()
TARGET = Path(args.target).expanduser().resolve()


def main() -> int:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    removed, kept = [], []
    for entry in report["installed"]:
        path = Path(entry["path"])
        if path.parent != TARGET:
            kept.append({"name": entry["name"], "reason": "outside skill root"})
            continue
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(entry["name"])
    print(json.dumps({"removed": len(removed), "kept": kept}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
