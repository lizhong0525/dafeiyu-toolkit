#!/usr/bin/env python3
"""Inject the audit JSON into the single-file HTML checker."""

from __future__ import annotations

import json
from pathlib import Path

import argparse

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="把体检结果灌进单文件 HTML 体检台")
parser.add_argument("--audit", default="skills-audit.json", help="audit_skills.py 产出的 JSON")
parser.add_argument("--template", default=str(HERE / "checker-template.html"), help="HTML 模板")
parser.add_argument("--out", default="skills-checker.html", help="输出文件")
args = parser.parse_args()

AUDIT = Path(args.audit).expanduser().resolve()
TEMPLATE = Path(args.template).expanduser().resolve()
OUT = Path(args.out).expanduser().resolve()


def main() -> int:
    data = json.loads(AUDIT.read_text(encoding="utf-8"))
    # `</script>` inside a JSON string would close the embedding tag early.
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024 / 1024:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
