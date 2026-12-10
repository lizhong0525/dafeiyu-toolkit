#!/usr/bin/env python3
"""Install the dafeiyu-skills library into the DeepSeek Harness user skill root.

DSH only discovers skills at depth 1 below a skill root, so the Hermes
``<category>/<skill>/SKILL.md`` layout is flattened to ``<skill>/SKILL.md``.
Every skill is validated before it is copied: the frontmatter needs a
kebab-case ``name`` and a non-empty ``description``, legacy invocation keys are
rewritten, and name collisions are resolved with a ``-dafeiyu`` suffix instead
of being dropped silently.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import yaml

import argparse

parser = argparse.ArgumentParser(description="把 dafeiyu-skills 安装进 DSH 技能目录")
parser.add_argument("--repo", default="dafeiyu-skills", help="技能库仓库根目录")
parser.add_argument("--target", default=str(Path.home() / ".dsh" / "skills"), help="DSH 技能根目录")
parser.add_argument("--report", default="skills-install-report.json", help="安装清单输出路径")
args = parser.parse_args()

REPO = Path(args.repo).expanduser().resolve()
TARGET = Path(args.target).expanduser().resolve()
REPORT = Path(args.report).expanduser().resolve()

# Platform/runtime incompatible on this Windows + DSH machine.
EXCLUDED = {
    "apple/apple-notes": "macOS only (memo CLI)",
    "apple/apple-reminders": "macOS only (remindctl CLI)",
    "apple/findmy": "macOS only (FindMy.app)",
    "apple/imessage": "macOS only (imsg CLI)",
    "autonomous-ai-agents/hermes-agent": "Hermes Agent runtime only",
    "autonomous-ai-agents/hermes-model-tuning": "Hermes Agent runtime only",
    "autonomous-ai-agents/hermes-messaging-gateway": "Hermes Agent runtime only",
    "software-development/inspecting-hermes-desktop-dom": "Hermes desktop CDP only",
}

SKILL_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
LEGACY_KEYS = {"disableModelInvocation", "modelInvocable", "userInvocable"}


def split_frontmatter(text: str):
    if not text.startswith("---"):
        return None, text
    end = text.find("\n---", 3)
    if end < 0:
        return None, text
    return text[3:end], text[end + 4 :]


def parse_skill(path: Path):
    raw = path.read_text(encoding="utf-8")
    head, body = split_frontmatter(raw)
    if head is None:
        return None, "missing frontmatter"
    try:
        data = yaml.safe_load(head)
    except yaml.YAMLError as exc:
        return None, f"invalid YAML: {exc}"
    if not isinstance(data, dict):
        return None, "frontmatter is not a mapping"
    name = data.get("name")
    desc = data.get("description")
    if not isinstance(name, str) or not name:
        return None, "missing name"
    if not isinstance(desc, str) or not desc.strip():
        return None, "missing description"
    legacy = LEGACY_KEYS & set(data)
    return (data, body, legacy), None


def rewrite_frontmatter(path: Path, name: str, desc: str, legacy: set[str]) -> None:
    """Rewrite the YAML header with a new name and kebab-case invocation keys."""
    raw = path.read_text(encoding="utf-8")
    head, body = split_frontmatter(raw)
    data = yaml.safe_load(head)
    data["name"] = name
    data["description"] = desc
    if "disableModelInvocation" in legacy:
        if data.get("disableModelInvocation"):
            data["disable-model-invocation"] = True
        data.pop("disableModelInvocation", None)
    if "modelInvocable" in legacy:
        if data.get("modelInvocable") is False:
            data["disable-model-invocation"] = True
        data.pop("modelInvocable", None)
    if "userInvocable" in legacy:
        if data.get("userInvocable") is False:
            data["user-invocable"] = False
        data.pop("userInvocable", None)
    text = "---\n" + yaml.safe_dump(
        data, allow_unicode=True, sort_keys=False, default_flow_style=False, width=1000
    ) + "---\n" + body
    path.write_text(text, encoding="utf-8")


def main() -> int:
    if not REPO.is_dir():
        print(f"repo not found: {REPO}", file=sys.stderr)
        return 2
    TARGET.mkdir(parents=True, exist_ok=True)

    existing = {p.name for p in TARGET.iterdir() if p.is_dir()}
    existing_md = {p.stem for p in TARGET.glob("*.md")}
    taken = existing | existing_md

    report = {
        "repo": str(REPO),
        "target": str(TARGET),
        "excluded": [{"path": k, "reason": v} for k, v in EXCLUDED.items()],
        "installed": [],
        "skipped": [],
        "renamed": [],
        "legacy_keys": [],
    }
    seen: dict[str, str] = {}

    candidates = sorted(REPO.rglob("SKILL.md"))
    for skill_md in candidates:
        skill_dir = skill_md.parent
        rel = skill_dir.relative_to(REPO).as_posix()
        if rel in EXCLUDED:
            continue
        parsed, error = parse_skill(skill_md)
        if parsed is None:
            report["skipped"].append({"dir": rel, "reason": error})
            continue
        data, _body, legacy = parsed
        name = data["name"].strip()
        desc = data["description"].strip()

        if not SKILL_NAME.match(name):
            # Keep the content, normalize the identifier to kebab-case.
            normalized = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
            if not normalized or not SKILL_NAME.match(normalized):
                report["skipped"].append(
                    {"dir": rel, "reason": f"invalid skill name {name!r} cannot be normalized"}
                )
                continue
            report["renamed"].append({"dir": rel, "from": name, "to": normalized, "why": "invalid name"})
            name = normalized

        original_name = name
        if name in seen or name in existing:
            owner = seen.get(name, "pre-existing user skill")
            name = f"{name}-dafeiyu"
            report["renamed"].append(
                {"dir": rel, "from": original_name, "to": name, "why": f"collision with {owner}"}
            )
        if name in taken:
            report["skipped"].append({"dir": rel, "reason": f"target name {name!r} already occupied"})
            continue

        dest = TARGET / name
        if (dest / "SKILL.md").exists():
            report["skipped"].append({"dir": rel, "reason": f"{dest} already exists"})
            continue

        shutil.copytree(skill_dir, dest)

        if legacy or name != original_name or data["description"] != desc:
            rewrite_frontmatter(dest / "SKILL.md", name, desc, legacy)
        if legacy:
            report["legacy_keys"].append({"skill": name, "keys": sorted(legacy)})

        taken.add(name)
        seen[name] = rel
        report["installed"].append(
            {
                "name": name,
                "dir": rel,
                "path": str(dest),
                "description": desc,
                "bytes": sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()),
            }
        )

    report["summary"] = {
        "candidates": len(candidates),
        "excluded": len(EXCLUDED),
        "installed": len(report["installed"]),
        "skipped": len(report["skipped"]),
        "renamed": len(report["renamed"]),
        "catalog_chars": sum(len(f'<skill name="{s["name"]}">{s["description"]}</skill>') for s in report["installed"]),
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    for item in report["skipped"]:
        print(f"SKIPPED {item['dir']}: {item['reason']}")
    for item in report["renamed"]:
        print(f"RENAMED {item['from']} -> {item['to']} ({item['why']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
