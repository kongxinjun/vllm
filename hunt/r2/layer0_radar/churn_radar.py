# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Churn radar: fetch recently merged high-churn PRs in target vLLM subsystems.

Uses `gh api` / `gh pr list` (local Mac, 0 GPU compute) to identify recently
merged PRs (>80 LOC or key bugfix/refactor) in:
  - kv_offload
  - simple_kv_offload
  - ec_transfer
  - vllm/models/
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

REPO = "vllm-project/vllm"

TARGET_SUBSYSTEMS: dict[str, tuple[str, ...]] = {
    "kv_offload": (
        "vllm/v1/kv_offload/",
        "vllm/distributed/kv_transfer/kv_connector/v1/offloading",
    ),
    "simple_kv_offload": (
        "vllm/v1/simple_kv_offload/",
        "vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload",
    ),
    "ec_transfer": ("vllm/distributed/ec_transfer/",),
    "vllm_models": ("vllm/models/",),
}

KEY_AUTHORS = {"orozery", "gty111", "gau-nernst", "Harry-Chen", "BugenZhao"}
KEYWORD_RE = re.compile(
    r"\b(fix|bug|race|leak|refactor|migrate|tier|offload|ec|preload|preempt|sm80|sm89|smem)\b",
    re.IGNORECASE,
)


def _run_gh(args: list[str], timeout: int = 60) -> str:
    proc = subprocess.run(
        ["gh", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _classify_files(paths: list[str]) -> list[str]:
    matched: list[str] = []
    for subsys, prefixes in TARGET_SUBSYSTEMS.items():
        if any(p.startswith(pref) for p in paths for pref in prefixes):
            matched.append(subsys)
    return matched


def _extract_model_dirs(paths: list[str]) -> list[str]:
    dirs: set[str] = set()
    for p in paths:
        if p.startswith("vllm/models/"):
            parts = p.split("/")
            if len(parts) >= 3 and not parts[2].endswith(".py"):
                dirs.add(parts[2])
    return sorted(dirs)


def fetch_recent_merged_prs(
    days: int = 7,
    min_loc: int = 80,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Query merged PRs in the last `days` days touching target subsystems."""
    since_date = (dt.datetime.now(dt.UTC) - dt.timedelta(days=days)).strftime(
        "%Y-%m-%d"
    )
    queries = [
        f"repo:{REPO} is:pr is:merged merged:>={since_date} kv_offload OR offloading OR simple_kv_offload OR SimpleCPUOffload",
        f"repo:{REPO} is:pr is:merged merged:>={since_date} ec_transfer OR ec_connector OR ECTiering OR ECCPU",
        f"repo:{REPO} is:pr is:merged merged:>={since_date} qwen4 OR deepseek_v41 OR glm5next OR minimax_m3",
        f"repo:{REPO} is:pr is:merged merged:>={since_date} kimi_k3 OR hy_v4 OR inkling2 OR nemotron_shortcut",
    ]
    pr_numbers: dict[int, dict[str, Any]] = {}
    for q in queries:
        try:
            raw = _run_gh(
                [
                    "api",
                    "-X",
                    "GET",
                    "search/issues",
                    "-f",
                    f"q={q}",
                    "-f",
                    "per_page=100",
                    "-f",
                    "sort=updated",
                    "-f",
                    "order=desc",
                ],
                timeout=45,
            )
            data = json.loads(raw)
        except Exception as exc:
            print(
                f"[churn_radar] search query failed ({q[:60]}...): {exc}",
                file=sys.stderr,
            )
            continue
        for item in data.get("items", []):
            num = int(item["number"])
            if num not in pr_numbers:
                pr_numbers[num] = {
                    "number": num,
                    "title": item.get("title", ""),
                    "author": (item.get("user") or {}).get("login", ""),
                    "url": item.get("html_url", ""),
                    "closed_at": item.get("closed_at", ""),
                }

    # Also supplement with local git log of merged PRs in target paths
    # so we never miss a PR whose title didn't match search keywords.
    try:
        git_out = subprocess.check_output(
            [
                "git",
                "log",
                "origin/main",
                f"--since={days} days ago",
                "--pretty=format:%H\t%s\t%aI",
                "--",
                "vllm/v1/kv_offload/",
                "vllm/v1/simple_kv_offload/",
                "vllm/distributed/kv_transfer/kv_connector/v1/offloading/",
                "vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py",
                "vllm/distributed/ec_transfer/",
                "vllm/models/",
            ],
            text=True,
            timeout=30,
        )
        for line in git_out.splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            sha, subj, committed_at = parts[0], parts[1], parts[2]
            m = re.search(r"\(#(\d+)\)\s*$", subj)
            if m:
                num = int(m.group(1))
                if num not in pr_numbers:
                    pr_numbers[num] = {
                        "number": num,
                        "title": subj,
                        "author": "",
                        "url": f"https://github.com/{REPO}/pull/{num}",
                        "closed_at": committed_at,
                        "commit_sha": sha,
                    }
    except Exception as exc:
        print(f"[churn_radar] git log supplement skipped: {exc}", file=sys.stderr)

    # Fetch file stats for candidate PRs (cap to `limit` most recent by PR number)
    results: list[dict[str, Any]] = []
    sorted_nums = sorted(pr_numbers.keys(), reverse=True)[:limit]
    for num in sorted_nums:
        meta = pr_numbers[num]
        try:
            pr_raw = _run_gh(
                [
                    "pr",
                    "view",
                    str(num),
                    "--repo",
                    REPO,
                    "--json",
                    "number,title,author,mergedAt,additions,deletions,changedFiles,files,url,labels",
                ],
                timeout=30,
            )
            info = json.loads(pr_raw)
        except Exception:
            continue
        if not info.get("mergedAt"):
            continue
        files = [f["path"] for f in info.get("files", []) if "path" in f]
        subsystems = _classify_files(files)
        if not subsystems:
            continue
        additions = int(info.get("additions", 0))
        deletions = int(info.get("deletions", 0))
        loc = additions + deletions
        title = info.get("title", meta.get("title", ""))
        author = (info.get("author") or {}).get("login", meta.get("author", ""))
        is_key_change = bool(KEYWORD_RE.search(title)) or author in KEY_AUTHORS
        if loc < min_loc and not is_key_change:
            continue
        results.append(
            {
                "number": num,
                "title": title,
                "author": author,
                "merged_at": info.get("mergedAt"),
                "url": info.get("url", meta.get("url")),
                "additions": additions,
                "deletions": deletions,
                "loc": loc,
                "changed_files": int(info.get("changedFiles", len(files))),
                "subsystems": subsystems,
                "model_dirs": _extract_model_dirs(files),
                "files": files[:40],
                "labels": [lb.get("name", "") for lb in info.get("labels", [])],
            }
        )

    results.sort(key=lambda r: (r["loc"], r["number"]), reverse=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="vLLM Wave 1 7-day churn radar")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--min-loc", type=int, default=80)
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    prs = fetch_recent_merged_prs(
        days=args.days, min_loc=args.min_loc, limit=args.limit
    )
    payload = {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "repo": REPO,
        "days": args.days,
        "min_loc": args.min_loc,
        "count": len(prs),
        "prs": prs,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"[churn_radar] wrote {len(prs)} PRs to {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
