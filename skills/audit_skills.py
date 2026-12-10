#!/usr/bin/env python3
"""Audit every skill installed under the DSH user skill root.

The audit answers one question: would DeepSeek Harness actually discover this
skill, and would it be safe and useful when it does? Each rule is reported with
a stable id so the HTML checker can explain a verdict instead of just colouring
a row.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import argparse

parser = argparse.ArgumentParser(description="体检 DSH 技能目录")
parser.add_argument("--root", default=str(Path.home() / ".dsh" / "skills"), help="DSH 技能根目录")
parser.add_argument("--install-report", default="skills-install-report.json", help="install-skills.py 产出的清单")
parser.add_argument("--out-json", default="skills-audit.json", help="体检结果 JSON")
parser.add_argument("--out-md", default="skills-audit.md", help="体检结果 Markdown")
args = parser.parse_args()

ROOT = Path(args.root).expanduser().resolve()
INSTALL_REPORT = Path(args.install_report).expanduser().resolve()
OUT_JSON = Path(args.out_json).expanduser().resolve()
OUT_MD = Path(args.out_md).expanduser().resolve()

SKILL_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
SECRET = re.compile(r"(sk-[A-Za-z0-9_\-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9\-]{10,})")
_USER = os.environ.get("USERNAME") or os.environ.get("USER") or ""
_NOT_ME = (r"(?!" + re.escape(_USER) + r"\b)") if _USER else r""
BROKEN_PATH = re.compile(r"[A-Za-z]:\\Users\\" + _NOT_ME + r"[^\\\s\"']+")
HERMES_HINT = re.compile(r"HERMES_HOME|hermes-agent|\.hermes\b|%LOCALAPPDATA%\\hermes", re.I)
HERMES_DEPENDENCY = re.compile(r"(\$env:HERMES_HOME|\$HERMES_HOME|%LOCALAPPDATA%\\hermes|~/\.hermes|C:\\Users\\[^\\]+\\.hermes)", re.I)
MACHINE_HINT = re.compile(
    r"(?:[A-Za-z]:\\Users\\" + _NOT_ME + r"[^\\\s\"']+|D:\\Users\\|\b192\.168\.\d+\.\d+\b)"
)
REF_RE = re.compile(r"(references/[\w.\-/]+\.md|scripts/[\w.\-/]+\.(?:py|ps1|sh|js|mjs))")

SEVERITY_ORDER = {"fail": 0, "warn": 1, "pass": 2, "info": 2}


def split_frontmatter(text: str):
    if not text.startswith("---"):
        return None, text
    end = text.find("\n---", 3)
    if end < 0:
        return None, text
    return text[3:end], text[end + 4 :]


def parse_frontmatter(block: str) -> dict:
    import yaml

    try:
        data = yaml.safe_load(block)
    except yaml.YAMLError as exc:  # noqa: BLE001
        raise ValueError(f"YAML 解析失败：{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("frontmatter 不是键值映射")
    return data


def category_of(rel_dir: str | None) -> str:
    if not rel_dir:
        return "unknown"
    return rel_dir.split("/")[0]


def file_inventory(skill_dir: Path) -> tuple[list[dict], dict]:
    files = []
    groups = {"scripts": 0, "references": 0, "templates": 0, "assets": 0}
    total = 0
    if not skill_dir.is_dir():
        return files, groups
    for entry in sorted(skill_dir.rglob("*")):
        if not entry.is_file():
            continue
        size = entry.stat().st_size
        total += size
        rel = entry.relative_to(skill_dir).as_posix()
        files.append({"path": rel, "bytes": size})
        head = rel.split("/")[0]
        if head in groups:
            groups[head] += 1
    return files, {**groups, "total_bytes": total, "file_count": len(files)}


def audit_skill(skill_dir: Path, install_map: dict[str, dict]) -> dict:
    name = skill_dir.name
    skill_md = skill_dir / "SKILL.md"
    issues: list[dict] = []
    meta = {"name": None, "description": None, "whenToUse": None, "extraKeys": []}
    body = ""

    if not skill_md.is_file():
        issues.append({"severity": "fail", "id": "missing-skill-md", "detail": "目录下没有 SKILL.md，DSH 不会把它当成技能"})
    else:
        raw = skill_md.read_text(encoding="utf-8", errors="replace")
        block, body = split_frontmatter(raw)
        if block is None:
            issues.append({"severity": "fail", "id": "missing-frontmatter", "detail": "文件开头不是 --- 分隔的 YAML frontmatter"})
        else:
            try:
                data = parse_frontmatter(block)
            except ValueError as exc:
                issues.append({"severity": "fail", "id": "bad-frontmatter", "detail": str(exc)})
                data = {}
            meta["name"] = data.get("name") if isinstance(data.get("name"), str) else None
            meta["description"] = data.get("description") if isinstance(data.get("description"), str) else None
            meta["whenToUse"] = data.get("whenToUse") if isinstance(data.get("whenToUse"), str) else None
            known = {"name", "description", "whenToUse", "metadata", "disable-model-invocation", "user-invocable"}
            meta["extraKeys"] = sorted(k for k in data if k not in known)
            if meta["name"] is None:
                issues.append({"severity": "fail", "id": "missing-name", "detail": "frontmatter 缺少 name"})
            elif not SKILL_NAME.match(meta["name"]):
                issues.append({"severity": "fail", "id": "invalid-name", "detail": f"name「{meta['name']}」不符合 DSH 的 kebab-case 规则"})
            elif meta["name"] != name:
                issues.append({"severity": "warn", "id": "name-dir-mismatch", "detail": f"目录名「{name}」与 frontmatter name「{meta['name']}」不一致，调用时要用 frontmatter 的名字"})
            if not meta["description"]:
                issues.append({"severity": "fail", "id": "missing-description", "detail": "缺少 description，技能目录里就不会出现触发语"})
            elif len(meta["description"]) > 500:
                issues.append({"severity": "warn", "id": "long-description", "detail": f"description 长 {len(meta['description'])} 字符，超过 DSH 目录 500 字符截断线"})
            for legacy in ("disableModelInvocation", "modelInvocable", "userInvocable"):
                if legacy in data:
                    issues.append({"severity": "fail", "id": "legacy-key", "detail": f"旧键 {legacy} 会让 DSH 整条忽略该技能"})
        if len(body.strip()) < 200:
            issues.append({"severity": "warn", "id": "thin-body", "detail": f"正文只有 {len(body.strip())} 字符，可能缺少可执行步骤"})
        for hit in SECRET.finditer(body):
            issues.append({"severity": "fail", "id": "secret", "detail": f"正文疑似包含真实密钥：{hit.group(0)[:8]}…"})
            break
        if HERMES_HINT.search(body):
            if HERMES_DEPENDENCY.search(body):
                issues.append({"severity": "warn", "id": "hermes-dependent", "detail": "正文把 HERMES_HOME/深路径写进命令，DSH 下执行前必须换成 DSH 对应路径"})
            else:
                issues.append({"severity": "info", "id": "hermes-mention", "detail": "正文提到 Hermes 运行时（多为来源说明），不影响在 DSH 里加载"})
        if MACHINE_HINT.search(body):
            issues.append({"severity": "warn", "id": "other-machine", "detail": "正文含原作者机器路径/内网 IP，跑之前要改成你的"})

    missing_refs = []
    if body:
        for ref in sorted(set(REF_RE.findall(body))):
            if not (skill_dir / ref).exists():
                missing_refs.append(ref)
    if missing_refs:
        issues.append({"severity": "warn", "id": "missing-reference", "detail": "正文引用了不存在的文件：" + ", ".join(missing_refs[:5])})

    files, groups = file_inventory(skill_dir)
    discovered = skill_md.is_file() and meta["name"] is not None
    if not discovered and skill_md.is_file():
        issues.append({"severity": "warn", "id": "not-discovered", "detail": "frontmatter 不完整，DSH 当前不会收录"})

    worst = "pass"
    for issue in issues:
        if SEVERITY_ORDER[issue["severity"]] < SEVERITY_ORDER[worst]:
            worst = issue["severity"]

    install = install_map.get(name)
    return {
        "dirName": name,
        "path": str(skill_dir),
        "name": meta["name"],
        "description": meta["description"],
        "whenToUse": meta["whenToUse"],
        "extraKeys": meta["extraKeys"],
        "category": category_of(install["dir"] if install else None),
        "sourceRepo": install["dir"] if install else None,
        "installedByThisTask": install is not None,
        "status": worst,
        "issues": issues,
        "bodyChars": len(body.strip()),
        "promptChars": len(f'<skill name="{meta["name"] or name}">{meta["description"] or ""}</skill>'),
        "files": files,
        "groups": groups,
        "missingRefs": missing_refs,
        "body": body.strip(),
        "bodyBytes": len(body.encode("utf-8")),
    }


def main() -> int:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    install_map = {}
    if INSTALL_REPORT.exists():
        report = json.loads(INSTALL_REPORT.read_text(encoding="utf-8"))
        install_map = {entry["name"]: entry for entry in report["installed"]}

    skills = [audit_skill(d, install_map) for d in sorted(ROOT.iterdir()) if d.is_dir()]
    skills.sort(key=lambda s: (SEVERITY_ORDER[s["status"]], s["name"] or s["dirName"]))

    counts = {"pass": 0, "warn": 0, "fail": 0}
    for skill in skills:
        counts[skill["status"]] += 1
    issue_counts: dict[str, int] = {}
    info_skills = 0
    for skill in skills:
        for issue in skill["issues"]:
            issue_counts[issue["id"]] = issue_counts.get(issue["id"], 0) + 1
        if any(i["severity"] == "info" for i in skill["issues"]):
            info_skills += 1
    installed = [s for s in skills if s["installedByThisTask"]]
    installed_fail = [s for s in installed if s["status"] == "fail"]
    prompt_chars = sum(s["promptChars"] for s in skills if s["status"] != "fail")

    payload = {
        "generatedAt": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "skillRoot": str(ROOT),
        "counts": counts,
        "issueCounts": issue_counts,
        "infoSkills": info_skills,
        "installedFail": len(installed_fail),
        "installedByThisTask": len(installed),
        "preExisting": len(skills) - len(installed),
        "promptChars": prompt_chars,
        "promptTokensEstimate": round(prompt_chars / 3.2),
        "totalDiskMB": round(sum(s["groups"]["total_bytes"] for s in skills) / 1024 / 1024, 1),
        "skills": skills,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# 技能体检报告",
        "",
        f"生成时间：{payload['generatedAt']}",
        f"技能根目录：`{payload['skillRoot']}`",
        "",
        f"- 通过 {counts['pass']} / 警告 {counts['warn']} / 不通过 {counts['fail']}",
        f"- 本次安装 {payload['installedByThisTask']} 个，原有 {payload['preExisting']} 个",
        f"- 技能目录提示词总量 {prompt_chars} 字符（约 {payload['promptTokensEstimate']} tokens）",
        "",
        "## 不通过与警告项",
        "",
    ]
    for skill in skills:
        if skill["status"] == "pass":
            continue
        lines.append(f"### {skill['name'] or skill['dirName']}（{skill['status']}）")
        lines.append("")
        for issue in skill["issues"]:
            lines.append(f"- **{issue['severity']}** `{issue['id']}`：{issue['detail']}")
        lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({k: payload[k] for k in ("counts", "installedByThisTask", "preExisting", "promptChars", "totalDiskMB")}, ensure_ascii=False, indent=2))
    for skill in skills:
        if skill["status"] != "pass":
            print(f"{skill['status'].upper():4} {skill['name'] or skill['dirName']}: " + "; ".join(i["id"] for i in skill["issues"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
