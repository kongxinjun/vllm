# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM Round 1 adversarial fuzzing & fault-injection framework."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# Known active upstream Open PRs to avoid duplicating work.
# Maps suite -> list of (pr_number, keywords_for_tagging).
ACTIVE_OPEN_PRS: dict[str, list[tuple[int, tuple[str, ...]]]] = {
    "multimodal": [
        (74319, ("audio", "pyav", "soundfile")),
        (63135, ("video", "frame")),
        (74209, ("image", "exif", "orientation")),
        (73051, ("multimodal", "hasher")),
        (73353, ("multimodal", "cache")),
        (76267, ("multimodal", "video")),
        (74050, ("multimodal", "audio")),
        (70337, ("multimodal", "image")),
        (76635, ("multimodal", "processor")),
        (76522, ("multimodal", "parse")),
        (76321, ("multimodal", "media")),
        (76218, ("multimodal", "video")),
        (75974, ("multimodal", "audio")),
    ],
    "kv_offload": [
        (76510, ("kv_offload", "cpu", "manager")),
        (76164, ("kv_offload", "arc")),
        (73372, ("kv_offload", "lru")),
        (73380, ("kv_offload", "tiering")),
        (76691, ("kv_offload", "offloading_connector")),
        (42903, ("kv_offload", "offload")),
        (76318, ("kv_offload", "retention")),
        (71306, ("kv_offload", "scheduler")),
        (76171, ("kv_offload", "async_lookup")),
        (75630, ("kv_offload", "fs")),
    ],
    "parser": [
        (76757, ("tool_parser", "reasoning")),
        (75736, ("qwen3", "qwen4")),
        (75098, ("deepseek",)),
        (74745, ("hermes", "mistral")),
        (71511, ("parser", "streaming")),
        (59821, ("tool_parser",)),
        (76684, ("reasoning",)),
        (76621, ("parser", "engine")),
    ],
}


@dataclass
class Finding:
    """Single reproducible failure or invariant violation."""

    suite: str
    target: str
    category: str
    summary: str
    repro_input: Any
    traceback: str
    overlap_pr_hints: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteReport:
    """Aggregated result of one fuzzing suite."""

    suite: str
    cases_run: int = 0
    cases_passed: int = 0
    cases_failed: int = 0
    cases_skipped: int = 0
    duration_s: float = 0.0
    notes: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "cases_run": self.cases_run,
            "cases_passed": self.cases_passed,
            "cases_failed": self.cases_failed,
            "cases_skipped": self.cases_skipped,
            "duration_s": round(self.duration_s, 3),
            "notes": self.notes,
            "findings": [f.to_dict() for f in self.findings],
        }


def match_open_prs(suite: str, target: str, summary: str = "") -> list[int]:
    """Return PR numbers from ACTIVE_OPEN_PRS whose keywords match target/summary."""
    haystack = f"{target} {summary}".lower()
    matched: list[int] = []
    for pr_num, keywords in ACTIVE_OPEN_PRS.get(suite, ()):
        if any(kw in haystack for kw in keywords):
            matched.append(pr_num)
    return matched
