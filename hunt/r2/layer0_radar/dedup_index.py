# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""3D PR deduplication index for vLLM Round 2 Wave 1.

Indexes Open PRs and recent Closed PRs (last 14 days) across:
  - kv_offload / simple_kv_offload
  - ec_transfer
  - vllm/models/
by three dimensions:
  1. file_paths
  2. subsystems / model_dirs
  3. symbols / keywords

Explicitly seeds known high-collision PRs (#77520, #77611, #77710, #77739, etc.)
and exports both a full radar report and a lightweight `dedup_snapshot.json`
for Colab triage auto-tagging.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from hunt.r2.layer0_radar.churn_radar import (
    REPO,
    _classify_files,
    _extract_model_dirs,
    _run_gh,
    fetch_recent_merged_prs,
)

# Explicit high-collision / do-not-touch PRs tracked by Wave 1 strategy.
SEEDED_AVOID_PRS: dict[int, dict[str, Any]] = {
    77520: {
        "reason": "EC connector subpackage refactor (mooncake/example/factory.py); merged on origin/main",
        "subsystems": ["ec_transfer"],
        "files": [
            "vllm/distributed/ec_transfer/ec_connector/factory.py",
            "vllm/distributed/ec_transfer/ec_connector/mooncake/",
            "vllm/distributed/ec_transfer/ec_connector/example/",
        ],
        "symbols": ["ECConnectorFactory", "mooncake", "ECExampleConnector"],
    },
    77611: {
        "reason": "EC encoder bypass PR in flight; avoid overlapping bypass logic",
        "subsystems": ["ec_transfer"],
        "files": ["vllm/distributed/ec_transfer/"],
        "symbols": ["encoder_bypass", "bypass", "ec_connector"],
    },
    77710: {
        "reason": "Active Open PR in target area; avoid collision",
        "subsystems": ["kv_offload", "ec_transfer"],
        "files": [],
        "symbols": [],
    },
    77739: {
        "reason": "Active Open PR in target area; avoid collision",
        "subsystems": ["kv_offload", "ec_transfer"],
        "files": [],
        "symbols": [],
    },
}

SYMBOL_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]{3,}|[a-z]+_[a-z0-9_]{3,})\b")
STOP_SYMBOLS = {
    "with",
    "from",
    "that",
    "this",
    "when",
    "after",
    "before",
    "into",
    "fix",
    "feat",
    "core",
    "perf",
    "test",
    "tests",
    "vllm",
    "main",
    "pull",
    "request",
}


def _extract_symbols(title: str, files: list[str]) -> list[str]:
    found: set[str] = set()
    for m in SYMBOL_RE.finditer(title):
        tok = m.group(1)
        if tok.lower() not in STOP_SYMBOLS and len(tok) <= 64:
            found.add(tok)
    for f in files:
        stem = Path(f).stem
        if stem and stem not in ("__init__", "utils", "base", "common", "config"):
            found.add(stem)
    return sorted(found)[:30]


def _search_pr_numbers(query: str, per_page: int = 100) -> list[dict[str, Any]]:
    try:
        raw = _run_gh(
            [
                "api",
                "-X",
                "GET",
                "search/issues",
                "-f",
                f"q={query}",
                "-f",
                f"per_page={per_page}",
                "-f",
                "sort=updated",
                "-f",
                "order=desc",
            ],
            timeout=45,
        )
        return json.loads(raw).get("items", [])
    except Exception as exc:
        print(f"[dedup_index] search failed ({query[:60]}...): {exc}", file=sys.stderr)
        return []


def _fetch_pr_details(number: int) -> dict[str, Any] | None:
    try:
        raw = _run_gh(
            [
                "pr",
                "view",
                str(number),
                "--repo",
                REPO,
                "--json",
                "number,title,state,author,url,updatedAt,mergedAt,closedAt,files,labels",
            ],
            timeout=25,
        )
        return json.loads(raw)
    except Exception:
        return None


def build_dedup_index(
    closed_days: int = 14,
    max_prs: int = 160,
) -> dict[str, Any]:
    """Build 3D deduplication index from Open PRs and recent Closed PRs."""
    since_closed = (dt.datetime.now(dt.UTC) - dt.timedelta(days=closed_days)).strftime(
        "%Y-%m-%d"
    )

    open_queries = [
        f"repo:{REPO} is:pr is:open kv_offload OR offloading OR SimpleCPUOffload OR simple_kv_offload",
        f"repo:{REPO} is:pr is:open ec_transfer OR ec_connector OR ECTiering OR ECCPU",
        f"repo:{REPO} is:pr is:open qwen4 OR deepseek_v41 OR glm5next OR minimax_m3",
        f"repo:{REPO} is:pr is:open kimi_k3 OR hy_v4 OR inkling2 OR sm80 OR sm89",
    ]
    closed_queries = [
        f"repo:{REPO} is:pr is:closed closed:>={since_closed} kv_offload OR offloading OR SimpleCPUOffload",
        f"repo:{REPO} is:pr is:closed closed:>={since_closed} ec_transfer OR ec_connector OR ECTiering OR ECCPU",
        f"repo:{REPO} is:pr is:closed closed:>={since_closed} qwen4 OR deepseek_v41 OR glm5next OR minimax_m3",
        f"repo:{REPO} is:pr is:closed closed:>={since_closed} kimi_k3 OR hy_v4 OR inkling2",
    ]

    candidate_nums: dict[int, str] = {}
    for num in SEEDED_AVOID_PRS:
        candidate_nums[num] = "seeded"

    for q in open_queries:
        for item in _search_pr_numbers(q, per_page=60):
            candidate_nums.setdefault(int(item["number"]), "open")

    for q in closed_queries:
        for item in _search_pr_numbers(q, per_page=40):
            candidate_nums.setdefault(int(item["number"]), "closed")

    # Prioritize seeded + newest PRs up to max_prs
    seeded_list = sorted(SEEDED_AVOID_PRS.keys(), reverse=True)
    other_list = sorted(
        (n for n in candidate_nums if n not in SEEDED_AVOID_PRS), reverse=True
    )
    selected = seeded_list + other_list[: max(0, max_prs - len(seeded_list))]

    entries: list[dict[str, Any]] = []
    by_file: dict[str, list[int]] = {}
    by_subsystem: dict[str, list[int]] = {}
    by_symbol: dict[str, list[int]] = {}

    for num in selected:
        info = _fetch_pr_details(num)
        seed = SEEDED_AVOID_PRS.get(num)
        if info is None and seed is None:
            continue
        title = (info or {}).get("title", f"PR #{num}")
        state = (info or {}).get("state", "UNKNOWN")
        author = ((info or {}).get("author") or {}).get("login", "")
        url = (info or {}).get("url", f"https://github.com/{REPO}/pull/{num}")
        files = [f["path"] for f in (info or {}).get("files", []) if "path" in f]
        if seed:
            files = sorted(set(files) | set(seed.get("files", [])))
        subsystems = _classify_files(files)
        if seed:
            subsystems = sorted(set(subsystems) | set(seed.get("subsystems", [])))
        if not subsystems and seed is None:
            # Check title fallback for target keywords
            low = title.lower()
            if "offload" in low:
                subsystems.append("kv_offload")
            if (
                "ec " in low
                or "[ec]" in low
                or "ec_connector" in low
                or "encoder" in low
            ):
                subsystems.append("ec_transfer")
            if any(
                m in low
                for m in (
                    "qwen4",
                    "deepseek_v41",
                    "glm5",
                    "minimax_m3",
                    "kimi_k3",
                    "hy_v4",
                    "inkling2",
                    "sm80",
                    "sm89",
                )
            ):
                subsystems.append("vllm_models")
            if not subsystems:
                continue

        model_dirs = _extract_model_dirs(files)
        symbols = _extract_symbols(title, files)
        if seed:
            symbols = sorted(set(symbols) | set(seed.get("symbols", [])))

        entry = {
            "number": num,
            "title": title,
            "state": state,
            "author": author,
            "url": url,
            "updated_at": (info or {}).get("updatedAt"),
            "merged_at": (info or {}).get("mergedAt"),
            "subsystems": subsystems,
            "model_dirs": model_dirs,
            "files": files[:40],
            "symbols": symbols,
            "seeded_avoid": seed is not None,
            "avoid_reason": seed["reason"] if seed else None,
        }
        entries.append(entry)

        for f in files[:40]:
            by_file.setdefault(f, []).append(num)
        for s in subsystems:
            by_subsystem.setdefault(s, []).append(num)
        for mdir in model_dirs:
            by_subsystem.setdefault(f"model:{mdir}", []).append(num)
        for sym in symbols:
            by_symbol.setdefault(sym.lower(), []).append(num)

    return {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "repo": REPO,
        "closed_days": closed_days,
        "total_indexed": len(entries),
        "open_count": sum(1 for e in entries if e["state"] == "OPEN"),
        "closed_or_merged_count": sum(1 for e in entries if e["state"] != "OPEN"),
        "seeded_avoid_prs": sorted(SEEDED_AVOID_PRS.keys()),
        "entries": entries,
        "index": {
            "by_file": by_file,
            "by_subsystem": by_subsystem,
            "by_symbol": by_symbol,
        },
    }


def make_lightweight_snapshot(dedup: dict[str, Any]) -> dict[str, Any]:
    """Create a compact snapshot suitable for committing to git & loading on Colab."""
    slim_entries = [
        {
            "number": e["number"],
            "state": e["state"],
            "title": e["title"],
            "subsystems": e["subsystems"],
            "model_dirs": e["model_dirs"],
            "files": e["files"][:15],
            "symbols": e["symbols"][:15],
            "seeded_avoid": e["seeded_avoid"],
            "avoid_reason": e["avoid_reason"],
        }
        for e in dedup["entries"]
    ]
    return {
        "generated_at": dedup["generated_at"],
        "repo": dedup["repo"],
        "total_indexed": dedup["total_indexed"],
        "open_count": dedup["open_count"],
        "seeded_avoid_prs": dedup["seeded_avoid_prs"],
        "entries": slim_entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Layer 0 radar (7d churn + 3D dedup index)"
    )
    parser.add_argument("--churn-days", type=int, default=7)
    parser.add_argument("--closed-days", type=int, default=14)
    parser.add_argument("--min-loc", type=int, default=80)
    parser.add_argument(
        "--radar-out",
        type=Path,
        default=Path("/Users/zwx/.orca/bots/oss/work/vllm-prs/r2-wave1-radar.json"),
    )
    parser.add_argument(
        "--snapshot-out",
        type=Path,
        default=Path("hunt/r2/dedup_snapshot.json"),
    )
    args = parser.parse_args()

    try:
        base_sha = subprocess.check_output(
            ["git", "rev-parse", "origin/main"], text=True
        ).strip()
    except Exception:
        base_sha = "unknown"

    print("[layer0_radar] Fetching 7-day merged churn PRs...", flush=True)
    churn_prs = fetch_recent_merged_prs(
        days=args.churn_days, min_loc=args.min_loc, limit=100
    )
    print(f"[layer0_radar] Churn PRs matched: {len(churn_prs)}", flush=True)

    print("[layer0_radar] Building 3D dedup index...", flush=True)
    dedup = build_dedup_index(closed_days=args.closed_days, max_prs=140)
    print(
        f"[layer0_radar] Dedup indexed: {dedup['total_indexed']} "
        f"(open={dedup['open_count']}, closed/merged={dedup['closed_or_merged_count']})",
        flush=True,
    )

    full_report = {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "origin_main_sha": base_sha,
        "churn_radar": {
            "days": args.churn_days,
            "min_loc": args.min_loc,
            "count": len(churn_prs),
            "prs": churn_prs,
        },
        "dedup_index": dedup,
    }

    args.radar_out.parent.mkdir(parents=True, exist_ok=True)
    args.radar_out.write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[layer0_radar] Wrote full radar to {args.radar_out}", flush=True)

    snapshot = make_lightweight_snapshot(dedup)
    snapshot["origin_main_sha"] = base_sha
    args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
    args.snapshot_out.write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[layer0_radar] Wrote snapshot to {args.snapshot_out}", flush=True)


if __name__ == "__main__":
    main()
