# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline/online collision radar and TIER_S triage classifier for Round 3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_RADAR_PATH = Path(__file__).resolve().parent / "radar.json"
_PATH_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_./-"
)


def load_radar(path: Path | None = None) -> dict[str, Any]:
    radar_path = path or DEFAULT_RADAR_PATH
    if not radar_path.exists():
        return {"open_pr_files": {}, "hot_zones_7d": {}, "target_seams": []}
    return json.loads(radar_path.read_text(encoding="utf-8"))


def extract_vllm_files_from_text(text: str) -> list[str]:
    """Extract unique repo-relative `vllm/.../*.py` paths from a traceback."""
    seen: list[str] = []
    pos = 0
    src = text or ""
    while True:
        idx = src.find("vllm/", pos)
        if idx < 0:
            break
        end = idx + 5
        while end < len(src) and src[end] in _PATH_CHARS:
            end += 1
        candidate = src[idx:end]
        if candidate.endswith(".py") and candidate not in seen:
            seen.append(candidate)
        pos = end
    return seen


def classify_finding(
    touched_files: list[str],
    radar: dict[str, Any],
    est_loc: int = 40,
    single_module: bool = True,
) -> dict[str, Any]:
    """Tag a failure using `radar.json` open-PR collision and 7-day churn data.

    Only zero-collision findings with estimated fix <=120 LOC in a single
    module receive `TIER_S`.
    """
    open_map: dict[str, list[int]] = radar.get("open_pr_files") or {}
    hot_zones: dict[str, int] = radar.get("hot_zones_7d") or {}

    collisions: dict[str, list[int]] = {}
    churn: dict[str, int] = {}
    for fpath in touched_files:
        prs = open_map.get(fpath) or []
        if prs:
            collisions[fpath] = prs
        if fpath in hot_zones:
            churn[fpath] = int(hot_zones[fpath])

    max_churn = max(churn.values(), default=0)
    if collisions:
        tier = "COLLISION_DEGRADED"
        reason = f"Overlaps open PR(s): {collisions}"
    elif not single_module or est_loc > 120:
        tier = "OVERSIZED_DEGRADED"
        reason = f"Exceeds 4-PR gate budget (est_loc={est_loc}, single={single_module})"
    elif max_churn >= 8:
        tier = "HOTZONE_CAUTION"
        reason = f"High 7-day churn ({max_churn} commits) on {churn}"
    else:
        tier = "TIER_S"
        reason = "Zero open-PR collision, low churn, <=120 LOC single-module candidate"

    return {
        "tier": tier,
        "reason": reason,
        "collisions": collisions,
        "churn_7d": churn,
        "touched_files": touched_files,
    }
