# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared lightweight infrastructure for vLLM Round 3 GPU hunting."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

RESULT_MARKER = "HUNT_R3_RESULT:"


@dataclass
class CaseResult:
    case_id: str
    suite: str
    status: str  # "passed" | "failed" | "timeout" | "skipped"
    returncode: int
    duration_s: float
    command: list[str]
    touched_files: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    error_summary: str = ""
    stdout_tail: str = ""
    stderr_tail: str = ""
    repro_path: str = ""
    triage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def emit_result(payload: dict[str, Any]) -> None:
    """Emit structured JSON payload on stdout for the parent runner."""
    print(f"{RESULT_MARKER}{json.dumps(payload, sort_keys=True)}", flush=True)


def parse_result_marker(stdout: str) -> dict[str, Any]:
    """Extract the last `HUNT_R3_RESULT:` JSON object from stdout."""
    for line in reversed((stdout or "").splitlines()):
        if line.startswith(RESULT_MARKER):
            raw = line[len(RESULT_MARKER) :].strip()
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {}
    return {}


def probe_gpu() -> dict[str, Any]:
    """Detect GPU model, SM capability, VRAM, torch & vLLM versions safely."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "cuda_available": False,
        "gpu_name": "cpu",
        "sm": "none",
        "vram_gb": 0.0,
        "profile": "cpu",
        "torch": "unavailable",
        "vllm": "unavailable",
    }
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 2)
            sm = f"sm{props.major}{props.minor}"
            info.update(
                {
                    "cuda_available": True,
                    "gpu_name": props.name,
                    "sm": sm,
                    "vram_gb": vram_gb,
                    "profile": "l4" if (sm == "sm89" or vram_gb < 30.0) else "a100",
                }
            )
    except Exception:
        pass
    try:
        import vllm

        info["vllm"] = getattr(vllm, "__version__", "unknown")
    except Exception:
        pass
    return info


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def assert_all_finite(values: list[float], label: str) -> None:
    bad = [v for v in values if not math.isfinite(v)]
    if bad:
        raise AssertionError(
            f"[{label}] Found {len(bad)} non-finite value(s), first={bad[0]}"
        )


def create_synthetic_lora_for_model(
    base_model_id_or_path: str,
    dst_dir: Path,
    rank: int = 8,
    alpha: float = 16.0,
    seed: int = 42,
    scale: float = 1.5,
    target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
) -> Path:
    """Create a tiny valid PEFT LoRA adapter on disk in <0.5s without downloads.

    Inspects the base model's `AutoConfig` to infer exact hidden/kv dimensions
    so weights always match any dense Llama/Qwen checkpoint (e.g. Qwen3-0.6B).
    """
    import torch
    from safetensors.torch import save_file
    from transformers import AutoConfig

    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(base_model_id_or_path)
    hidden = int(cfg.hidden_size)
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    head_dim = int(getattr(cfg, "head_dim", hidden // num_heads))
    num_layers = int(cfg.num_hidden_layers)

    proj_out = {
        "q_proj": num_heads * head_dim,
        "k_proj": num_kv_heads * head_dim,
        "v_proj": num_kv_heads * head_dim,
        "o_proj": hidden,
    }
    proj_in = {
        "q_proj": hidden,
        "k_proj": hidden,
        "v_proj": hidden,
        "o_proj": num_heads * head_dim,
    }

    gen = torch.Generator(device="cpu").manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for layer_idx in range(num_layers):
        for mod in target_modules:
            in_dim = proj_in[mod]
            out_dim = proj_out[mod]
            prefix = f"base_model.model.model.layers.{layer_idx}.self_attn.{mod}"
            # Non-zero A and B so adapter produces unmistakable logit shift.
            lora_a = torch.randn(
                (rank, in_dim), generator=gen, dtype=torch.bfloat16
            ) * (scale / math.sqrt(in_dim))
            lora_b = torch.randn(
                (out_dim, rank), generator=gen, dtype=torch.bfloat16
            ) * (scale / math.sqrt(rank))
            tensors[f"{prefix}.lora_A.weight"] = lora_a.contiguous()
            tensors[f"{prefix}.lora_B.weight"] = lora_b.contiguous()

    save_file(tensors, str(dst_dir / "adapter_model.safetensors"))
    adapter_cfg = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_model_id_or_path,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "r": rank,
        "target_modules": list(target_modules),
        "task_type": "CAUSAL_LM",
    }
    (dst_dir / "adapter_config.json").write_text(
        json.dumps(adapter_cfg, indent=2), encoding="utf-8"
    )
    return dst_dir


def write_repro_launcher(
    repro_dir: Path,
    case_id: str,
    command: list[str],
    env_overrides: dict[str, str],
    error_summary: str,
) -> Path:
    """Emit a self-contained minimal repro script for a failed case."""
    repro_dir.mkdir(parents=True, exist_ok=True)
    repro_file = repro_dir / f"repro_{case_id}.py"
    script = f'''#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Auto-generated minimal reproducer for {case_id}.

Original failure: {error_summary}
"""

import os
import subprocess
import sys

ENV_OVERRIDES = {env_overrides!r}
CMD = {command!r}


def main() -> int:
    env = os.environ.copy()
    env.update(ENV_OVERRIDES)
    cmd = [sys.executable if i == 0 else arg for i, arg in enumerate(CMD)]
    print("Running:", " ".join(cmd), flush=True)
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
'''
    repro_file.write_text(script, encoding="utf-8")
    return repro_file


def run_isolated_case(
    *,
    case_id: str,
    suite: str,
    command: list[str],
    timeout_s: int = 120,
    env_overrides: dict[str, str] | None = None,
    repro_dir: Path | None = None,
    cooldown_on_fail_s: float = 2.0,
) -> CaseResult:
    """Execute one case in a fresh subprocess with hard timeout and VRAM cooldown."""
    env = os.environ.copy()
    overrides = dict(env_overrides or {})
    env.update(overrides)
    start = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        duration_s = round(time.monotonic() - start, 2)
        parsed = parse_result_marker(proc.stdout)
        status = parsed.get("status")
        if status not in ("passed", "failed", "skipped"):
            status = "passed" if proc.returncode == 0 else "failed"
        error_summary = parsed.get("error_summary", "")
        if not error_summary and status == "failed":
            tail_lines = (proc.stderr or proc.stdout or "").strip().splitlines()
            error_summary = (
                tail_lines[-1][:240] if tail_lines else f"rc={proc.returncode}"
            )
        result = CaseResult(
            case_id=case_id,
            suite=suite,
            status=status,
            returncode=proc.returncode,
            duration_s=duration_s,
            command=command,
            touched_files=list(parsed.get("touched_files") or []),
            metrics=dict(parsed.get("metrics") or {}),
            error_summary=error_summary,
            stdout_tail=(proc.stdout or "")[-2000:],
            stderr_tail=(proc.stderr or "")[-2000:],
        )
    except subprocess.TimeoutExpired as exc:
        duration_s = round(time.monotonic() - start, 2)
        out = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        err = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        result = CaseResult(
            case_id=case_id,
            suite=suite,
            status="timeout",
            returncode=-1,
            duration_s=duration_s,
            command=command,
            error_summary=f"Timed out after {timeout_s}s",
            stdout_tail=out[-2000:],
            stderr_tail=err[-2000:],
        )

    if result.status in ("failed", "timeout"):
        if repro_dir is not None:
            rpath = write_repro_launcher(
                repro_dir, case_id, command, overrides, result.error_summary
            )
            result.repro_path = str(rpath)
        if cooldown_on_fail_s > 0:
            # Allow driver to finish reclaiming VRAM before next engine init.
            time.sleep(cooldown_on_fail_s)

    return result
