# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate summary.json, summary.md (Tier S -> Tier A sorted), and repro scripts."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any

from hunt.r2.layer4_triage.crash_classifier import (
    classify_record,
    load_dedup_snapshot,
)
from hunt.r2.layer4_triage.minimizer import write_repro_script

TIER_ORDER = {"TIER_S": 0, "TIER_A": 1, "TIER_B": 2, "TIER_C": 3}


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def load_jsonl_records(jsonl_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not jsonl_path.exists():
        return records
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def build_summary_bundle(
    *,
    jsonl_path: Path,
    out_dir: Path,
    env_info: dict[str, Any] | None = None,
    snapshot_path: Path | None = None,
) -> dict[str, Any]:
    """Classify all records in `jsonl_path`, write `summary.json`, `summary.md`,
    and repro launchers for Tier S / Tier A findings."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_jsonl_records(jsonl_path)
    snapshot = load_dedup_snapshot(snapshot_path)

    triaged: list[dict[str, Any]] = []
    counts_by_status: dict[str, int] = {}
    counts_by_tier: dict[str, int] = {
        "TIER_S": 0,
        "TIER_A": 0,
        "TIER_B": 0,
        "TIER_C": 0,
    }
    repro_dir = out_dir / "repros"

    for rec in records:
        st = rec.get("status", "failed")
        counts_by_status[st] = counts_by_status.get(st, 0) + 1
        triage = classify_record(rec, snapshot=snapshot).to_dict()
        rec["triage"] = triage
        tier = triage["tier"]
        counts_by_tier[tier] = counts_by_tier.get(tier, 0) + 1
        if tier in ("TIER_S", "TIER_A") and st not in ("passed", "skipped"):
            repro_path = write_repro_script(rec, repro_dir)
            rec["repro_script"] = str(repro_path)
        triaged.append(rec)

    triaged.sort(
        key=lambda r: (
            TIER_ORDER.get((r.get("triage") or {}).get("tier", "TIER_C"), 9),
            r.get("suite", ""),
            r.get("case_id", ""),
        )
    )

    summary = {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_sha(),
        "env_info": env_info or {},
        "total_cases": len(triaged),
        "counts_by_status": counts_by_status,
        "counts_by_tier": counts_by_tier,
        "findings": [
            r for r in triaged if r.get("status") not in ("passed", "skipped")
        ],
        "all_cases": [
            {
                "case_id": r.get("case_id"),
                "suite": r.get("suite"),
                "status": r.get("status"),
                "duration_s": r.get("duration_s"),
                "tier": (r.get("triage") or {}).get("tier"),
                "category": (r.get("triage") or {}).get("category"),
                "collision_risk": (r.get("triage") or {}).get("collision_risk"),
            }
            for r in triaged
        ],
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Render concise Markdown report sorted Tier S -> Tier A -> Tier B
    md_lines: list[str] = [
        "# vLLM Round 2 Wave 1 — Execution Summary",
        "",
        f"- **Generated at**: `{summary['generated_at']}`",
        f"- **Git HEAD**: `{summary['git_head']}`",
        f"- **Total cases**: `{summary['total_cases']}`",
        f"- **By status**: `{json.dumps(counts_by_status)}`",
        f"- **By tier**: `{json.dumps(counts_by_tier)}`",
        "",
    ]

    actionable = [
        r
        for r in summary["findings"]
        if (r.get("triage") or {}).get("tier") in ("TIER_S", "TIER_A", "TIER_B")
    ]
    if not actionable:
        md_lines.append("No Tier S / Tier A / Tier B failures detected in this run.")
    else:
        md_lines.append("## Actionable Findings (Sorted TIER_S → TIER_A → TIER_B)")
        md_lines.append("")
        for rec in actionable:
            tr = rec["triage"]
            md_lines.append(
                f"### [{tr['tier']}] `{rec['case_id']}` ({rec['suite']}) — `{tr['category']}`"
            )
            md_lines.append(
                f"- **Status**: `{rec['status']}` (rc={rec['exit_code']}, {rec['duration_s']}s)"
            )
            md_lines.append(f"- **Reason**: {tr['reason']}")
            md_lines.append(f"- **Collision risk**: `{tr['collision_risk']}`")
            if tr.get("collision_prs"):
                pr_str = ", ".join(
                    f"#{p['number']}({p['state']})" for p in tr["collision_prs"]
                )
                md_lines.append(f"- **Potential colliding PRs**: {pr_str}")
            if rec.get("repro_script"):
                md_lines.append(f"- **Repro script**: `{rec['repro_script']}`")
            md_lines.append(
                f"- **Command**: `{' '.join(str(x) for x in rec.get('command', []))}`"
            )
            stderr_snippet = (
                rec.get("stderr_tail") or rec.get("stdout_tail") or ""
            ).strip()
            if stderr_snippet:
                tail_lines = "\n".join(stderr_snippet.splitlines()[-25:])
                md_lines.append("```text")
                md_lines.append(tail_lines)
                md_lines.append("```")
            md_lines.append("")

    (out_dir / "summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary
