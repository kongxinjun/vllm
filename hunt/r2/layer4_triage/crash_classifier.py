# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Automatic crash classifier (TIER_S / TIER_A / TIER_B / TIER_C) + 3D PR dedup tagger."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "dedup_snapshot.json"

# Pattern tables ordered by priority
TIER_S_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gpu_cpu_sync", re.compile(r"(Implicit )?GPU<->CPU sync detected", re.I)),
    (
        "cuda_ima",
        re.compile(
            r"illegal memory access|device-side assert|an illegal instruction|CUDA error: misaligned",
            re.I,
        ),
    ),
    (
        "triton_oom_smem",
        re.compile(r"OutOfResources: out of resource: shared memory", re.I),
    ),
    (
        "block_or_vram_leak",
        re.compile(
            r"block leak detected|VRAM leak detected|in-flight transfers leaked|Chunk pool leak",
            re.I,
        ),
    ),
    (
        "metamorphic_divergence",
        re.compile(
            r"divergence exceeds near-tie|exact token mismatch|non-finite logprob|non-finite values",
            re.I,
        ),
    ),
    ("assertion_invariant", re.compile(r"\bAssertionError\b")),
    (
        "deadlock_timeout",
        re.compile(r"did not converge within|Timed out waiting|hung", re.I),
    ),
    (
        "segfault_abort",
        re.compile(r"Segmentation fault|SIGSEGV|SIGABRT|Aborted \(core dumped\)", re.I),
    ),
)

TIER_A_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sm_capability_unwrapped",
        re.compile(
            r"compute capability|sm_?8[09]|sm_?90|FP8.*not supported|Unsupported.*arch|ptxas.*error|NVPTX",
            re.I,
        ),
    ),
    (
        "triton_compile_err",
        re.compile(r"triton\.compiler\.errors\.CompilationError|PTXASError", re.I),
    ),
)

TIER_C_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "cuda_oom",
        re.compile(
            r"CUDA out of memory|OutOfMemoryError|torch\.OutOfMemoryError", re.I
        ),
    ),
    (
        "expected_value_error",
        re.compile(r"ValueError:.*not supported|NotImplementedError:", re.I),
    ),
    (
        "gated_or_network",
        re.compile(
            r"GatedRepoError|401 Client Error|ConnectionError|ReadTimeout", re.I
        ),
    ),
)

FILE_PATH_RE = re.compile(r"(vllm/[A-Za-z0-9_./-]+\.py)")


@dataclass
class TriageResult:
    tier: str  # TIER_S | TIER_A | TIER_B | TIER_C
    category: str
    reason: str
    matched_files: list[str] = field(default_factory=list)
    collision_risk: str = "none"  # none | low | high
    collision_prs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_dedup_snapshot(path: Path | None = None) -> dict[str, Any]:
    target = path or DEFAULT_SNAPSHOT_PATH
    if not target.exists():
        return {"entries": [], "seeded_avoid_prs": []}
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {"entries": [], "seeded_avoid_prs": []}


def _check_collisions(
    text: str,
    suite: str,
    matched_files: list[str],
    snapshot: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    entries = snapshot.get("entries", [])
    if not entries:
        return "none", []

    low_text = text.lower()
    suite_low = suite.lower()
    file_set = set(matched_files)
    hits: list[dict[str, Any]] = []

    for e in entries:
        score = 0
        reasons: list[str] = []

        # Dimension 1: exact or prefix file path match
        for ef in e.get("files", []):
            if ef in file_set or any(mf.startswith(ef) for mf in file_set):
                score += 3
                reasons.append(f"file:{ef}")
                break

        # Dimension 2: subsystem / model_dir match
        for mdir in e.get("model_dirs", []):
            if mdir.lower() in low_text or mdir.lower() in suite_low:
                score += 2
                reasons.append(f"model:{mdir}")
                break

        # Dimension 3: symbol match
        sym_hits = [
            sym
            for sym in e.get("symbols", [])
            if len(sym) >= 5 and sym.lower() in low_text
        ]
        if sym_hits:
            score += min(2, len(sym_hits))
            reasons.append(f"sym:{','.join(sym_hits[:2])}")

        if score >= 3 or (e.get("seeded_avoid") and score >= 2):
            hits.append(
                {
                    "number": e["number"],
                    "state": e.get("state", "UNKNOWN"),
                    "title": e.get("title", ""),
                    "score": score,
                    "seeded_avoid": bool(e.get("seeded_avoid")),
                    "reasons": reasons,
                }
            )

    hits.sort(key=lambda h: (h["seeded_avoid"], h["score"], h["number"]), reverse=True)
    if not hits:
        return "none", []
    if any(h["seeded_avoid"] or h["score"] >= 4 for h in hits):
        return "high", hits[:5]
    return "low", hits[:5]


def classify_record(
    record: dict[str, Any],
    snapshot: dict[str, Any] | None = None,
) -> TriageResult:
    """Classify a single CaseRecord dict into TIER_S / TIER_A / TIER_B / TIER_C."""
    status = record.get("status", "failed")
    if status in ("passed", "skipped"):
        return TriageResult(tier="TIER_C", category=status, reason=f"Case {status}")

    combined = f"{record.get('stdout_tail', '')}\n{record.get('stderr_tail', '')}"
    matched_files = sorted(set(FILE_PATH_RE.findall(combined)))
    suite = str(record.get("suite", ""))
    snap = snapshot if snapshot is not None else load_dedup_snapshot()

    if status == "timeout":
        risk, prs = _check_collisions(combined, suite, matched_files, snap)
        return TriageResult(
            tier="TIER_S",
            category="timeout_deadlock",
            reason=f"Timed out after {record.get('duration_s')}s (possible deadlock/hang)",
            matched_files=matched_files[:10],
            collision_risk=risk,
            collision_prs=prs,
        )

    for cat, pat in TIER_S_PATTERNS:
        m = pat.search(combined)
        if m:
            risk, prs = _check_collisions(combined, suite, matched_files, snap)
            return TriageResult(
                tier="TIER_S",
                category=cat,
                reason=f"Matched Tier-S signature ({cat}): {m.group(0)}",
                matched_files=matched_files[:10],
                collision_risk=risk,
                collision_prs=prs,
            )

    for cat, pat in TIER_C_PATTERNS:
        m = pat.search(combined)
        if m:
            return TriageResult(
                tier="TIER_C",
                category=cat,
                reason=f"Expected / environment error ({cat}): {m.group(0)}",
                matched_files=matched_files[:10],
            )

    for cat, pat in TIER_A_PATTERNS:
        m = pat.search(combined)
        if m:
            risk, prs = _check_collisions(combined, suite, matched_files, snap)
            return TriageResult(
                tier="TIER_A",
                category=cat,
                reason=f"Matched Tier-A arch guard gap ({cat}): {m.group(0)}",
                matched_files=matched_files[:10],
                collision_risk=risk,
                collision_prs=prs,
            )

    risk, prs = _check_collisions(combined, suite, matched_files, snap)
    return TriageResult(
        tier="TIER_B",
        category="unclassified_failure",
        reason=f"Non-zero exit_code={record.get('exit_code')}",
        matched_files=matched_files[:10],
        collision_risk=risk,
        collision_prs=prs,
    )
