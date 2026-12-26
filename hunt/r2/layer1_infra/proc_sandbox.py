# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Subprocess-isolated execution sandbox with streaming JSONL persistence.

Each experiment case runs in its own child process (`VLLM_WORKER_MULTIPROC_METHOD=spawn`,
hard timeout 180-240s) so CUDA IMA / deadlocks never poison subsequent cases.
Results are appended to a JSONL file and fsync'd immediately after every case
to survive Colab disconnects.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CaseRecord:
    case_id: str
    suite: str
    status: str  # "passed" | "failed" | "timeout" | "skipped" | "error"
    exit_code: int
    duration_s: float
    command: list[str]
    started_at: str
    finished_at: str
    stdout_tail: str = ""
    stderr_tail: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    triage: dict[str, Any] | None = None


def _tail(text: str, max_chars: int = 8000) -> str:
    if len(text) <= max_chars:
        return text
    return f"...[truncated {len(text) - max_chars} chars]...\n" + text[-max_chars:]


def cleanup_shm_artifacts(prefix: str = "vllm_") -> int:
    """Remove leftover /dev/shm files created by crashed vLLM workers."""
    shm = Path("/dev/shm")
    if not shm.is_dir():
        return 0
    removed = 0
    for p in shm.iterdir():
        if p.name.startswith(prefix):
            try:
                p.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
                return
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait(timeout=5)
    except Exception:
        pass


def append_jsonl(jsonl_path: Path, record: CaseRecord) -> None:
    """Append one CaseRecord as a JSON line and flush+fsync immediately."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(asdict(record), ensure_ascii=False)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def load_completed_case_ids(jsonl_path: Path) -> set[str]:
    """Read previously completed case IDs from a JSONL log for --resume."""
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if cid := obj.get("case_id"):
                    done.add(str(cid))
            except json.JSONDecodeError:
                continue
    return done


def run_isolated_case(
    *,
    case_id: str,
    suite: str,
    command: list[str],
    jsonl_path: Path | None = None,
    timeout_s: int = 210,
    env_overrides: dict[str, str] | None = None,
    cwd: Path | None = None,
    meta: dict[str, Any] | None = None,
    cleanup_shm: bool = False,
    post_timeout_cooldown_s: float = 3.0,
) -> CaseRecord:
    """Run one test case in a fresh process group with hard timeout & JSONL logging."""
    env = os.environ.copy()
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    env.setdefault("PYTHONUNBUFFERED", "1")
    if env_overrides:
        env.update(env_overrides)

    started_at = dt.datetime.now(dt.UTC).isoformat()
    t0 = time.monotonic()

    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(cwd) if cwd else None,
        start_new_session=(os.name == "posix"),
    )

    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        rc = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        partial_out = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        partial_err = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        _kill_process_group(proc)
        try:
            rem_out, rem_err = proc.communicate(timeout=5)
        except Exception:
            rem_out, rem_err = "", ""
        stdout = partial_out + (rem_out or "")
        stderr = partial_err + (rem_err or "")
        rc = -9
        # Wait for killed CUDA worker processes to finish releasing GPU memory
        # before the next case begins determine_available_memory() profiling.
        if post_timeout_cooldown_s > 0:
            time.sleep(post_timeout_cooldown_s)

    duration_s = round(time.monotonic() - t0, 3)
    finished_at = dt.datetime.now(dt.UTC).isoformat()

    if timed_out:
        status = "timeout"
    elif rc == 0:
        status = "passed"
    elif rc == 5:
        # pytest exit code 5 = no tests collected / all deselected
        status = "skipped"
    else:
        status = "failed"

    if cleanup_shm:
        cleanup_shm_artifacts("vllm_ec_")

    record = CaseRecord(
        case_id=case_id,
        suite=suite,
        status=status,
        exit_code=rc,
        duration_s=duration_s,
        command=command,
        started_at=started_at,
        finished_at=finished_at,
        stdout_tail=_tail(stdout or ""),
        stderr_tail=_tail(stderr or ""),
        meta=dict(meta or {}),
    )
    if jsonl_path is not None:
        append_jsonl(jsonl_path, record)
    return record


def python_module_cmd(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]
