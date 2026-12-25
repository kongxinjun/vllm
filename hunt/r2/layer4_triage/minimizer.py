# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-factor config ablation and minimal repro script generator."""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Any


def single_factor_ablation(
    failing_config: dict[str, Any],
    baseline_defaults: dict[str, Any],
    reproduces_fn: Callable[[dict[str, Any]], bool],
) -> dict[str, Any]:
    """Greedily revert each config key back to baseline_defaults while failure persists.

    Returns the minimal subset of non-default config keys still reproducing the bug.
    """
    current = dict(failing_config)
    for key, default_val in baseline_defaults.items():
        if key not in current or current[key] == default_val:
            continue
        trial = dict(current)
        trial[key] = default_val
        if reproduces_fn(trial):
            current = trial
    return {
        k: v
        for k, v in current.items()
        if k not in baseline_defaults or baseline_defaults[k] != v
    }


def write_repro_script(record: dict[str, Any], out_dir: Path) -> Path:
    """Emit a self-contained runnable reproduction shell/python launcher for a failure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(
        c if c.isalnum() or c in ("-", "_") else "_"
        for c in str(record.get("case_id", "case"))
    )
    script_path = out_dir / f"repro_{safe_id}.py"
    cmd = record.get("command", [])
    cmd_str = " ".join(shlex.quote(str(x)) for x in cmd)
    meta_json = json.dumps(record.get("meta", {}), indent=2, ensure_ascii=False)
    triage_json = json.dumps(record.get("triage", {}), indent=2, ensure_ascii=False)

    content = f'''#!/usr/bin/env python3
"""Auto-generated minimal reproduction launcher for {record.get("case_id")}.

Suite: {record.get("suite")}
Original status: {record.get("status")} (exit_code={record.get("exit_code")})
Command: {cmd_str}
"""

import os
import subprocess
import sys

COMMAND = {cmd!r}
META = {meta_json}
TRIAGE = {triage_json}


def main() -> int:
    env = os.environ.copy()
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    print("Running:", " ".join(COMMAND), flush=True)
    proc = subprocess.run(COMMAND, env=env, check=False)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
'''
    script_path.write_text(content, encoding="utf-8")
    return script_path
