# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""M1 Steady-state GPU<->CPU sync oracle (`VLLM_GPU_SYNC_CHECK=error`)."""

from __future__ import annotations

import re
from dataclasses import dataclass

SYNC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "explicit_gpu_cpu_sync",
        re.compile(r"GPU<->CPU sync detected", re.IGNORECASE),
    ),
    (
        "implicit_gpu_cpu_sync",
        re.compile(r"Implicit GPU<->CPU sync detected", re.IGNORECASE),
    ),
    (
        "torch_sync_warning",
        re.compile(r"called a synchronizing CUDA operation", re.IGNORECASE),
    ),
)


@dataclass(frozen=True)
class SyncCheckFinding:
    kind: str
    line: str


def sync_check_env(mode: str = "error") -> dict[str, str]:
    """Return environment overrides to enable `VLLM_GPU_SYNC_CHECK`."""
    if mode not in ("error", "warn"):
        raise ValueError(f"Unsupported sync check mode: {mode!r}")
    return {"VLLM_GPU_SYNC_CHECK": mode}


def scan_logs_for_sync_violations(text: str) -> list[SyncCheckFinding]:
    """Parse stdout/stderr for explicit or implicit GPU<->CPU sync violations."""
    findings: list[SyncCheckFinding] = []
    for raw_line in text.splitlines():
        for kind, pat in SYNC_PATTERNS:
            if pat.search(raw_line):
                findings.append(SyncCheckFinding(kind=kind, line=raw_line.strip()))
                break
    return findings
