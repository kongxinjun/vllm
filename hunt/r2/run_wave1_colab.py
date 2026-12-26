# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Wave 1 CLI entrypoint for Mac CPU & Colab A100/L4 GPU execution.

Features:
  - `--profile cpu|a100|l4|auto` (auto-detects GPU SM & VRAM when CUDA available)
  - `--suites exp1,exp2,exp3` (or `all`)
  - `--out-dir <path>` (writes streaming `results.jsonl`, `summary.json`,
    `summary.md`, and `repros/` launchers)
  - `--time-budget-min 40` (gracefully stops scheduling new cases when budget nears)
  - `--resume` (skips case_ids already persisted in `results.jsonl`)
  - Every case runs in an isolated subprocess via `proc_sandbox.run_isolated_case`
    so a single crash/timeout never aborts the sweep.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from hunt.r2.layer1_infra.bootstrap import probe_system
from hunt.r2.layer1_infra.proc_sandbox import (
    load_completed_case_ids,
    python_module_cmd,
    run_isolated_case,
)
from hunt.r2.layer3_suites.exp1_kv_offload_gpu import (
    build_exp1_gpu_plan,
    build_exp1b_tiering_plan,
)
from hunt.r2.layer3_suites.exp2_ec_transfer_vlm import build_exp2_gpu_plan
from hunt.r2.layer3_suites.exp3_arch_blindspot import (
    build_exp3_gpu_plan,
    build_exp3b_l4_plan,
)
from hunt.r2.layer4_triage.pr_bundle import build_summary_bundle


def detect_profile(probe: dict[str, Any]) -> str:
    torch_info = probe.get("torch") or {}
    if not torch_info.get("cuda_available"):
        return "cpu"
    vram = float(torch_info.get("vram_gb") or 0.0)
    sm = str(torch_info.get("sm") or "")
    if sm == "sm89" or vram < 30.0:
        return "l4"
    return "a100"


def build_cpu_plan(suites: set[str], max_examples: int = 25) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    if "exp1" in suites or "exp1c" in suites:
        cases.append(
            {
                "case_id": "exp1c_cpu_state_machines",
                "suite": "exp1_kv_offload",
                "command": python_module_cmd(
                    "hunt.r2.layer3_suites.exp1_kv_offload_gpu",
                    "--mode",
                    "exp1c",
                    "--max-examples",
                    str(max_examples),
                ),
                "timeout_s": 180,
                "env": {},
            }
        )
    if "exp1" in suites or "exp1d" in suites or "exp1b_tiering" in suites:
        cases.append(
            {
                "case_id": "exp1d_tiering_stateful_sm",
                "suite": "exp1_kv_offload",
                "command": python_module_cmd(
                    "hunt.r2.layer3_suites.exp1d_tiering_stateful",
                    "--max-examples",
                    str(max(max_examples, 50)),
                ),
                "timeout_s": 240,
                "env": {},
            }
        )
    if "exp2" in suites:
        cases.append(
            {
                "case_id": "exp2a_ec_cpu_state_machines",
                "suite": "exp2_ec_transfer",
                "command": python_module_cmd(
                    "hunt.r2.layer3_suites.exp2_ec_transfer_vlm",
                    "--mode",
                    "exp2a",
                    "--max-examples",
                    str(max_examples),
                ),
                "timeout_s": 180,
                "env": {},
            }
        )
    if "exp3" in suites or "exp3c" in suites or "exp3b" in suites:
        cases.append(
            {
                "case_id": "exp3c_cpu_contract_scan",
                "suite": "exp3_arch_blindspot",
                "command": python_module_cmd(
                    "hunt.r2.layer3_suites.exp3_arch_blindspot",
                    "--mode",
                    "exp3c",
                ),
                "timeout_s": 120,
                "env": {},
            }
        )
    return cases


def build_plan(
    profile: str, suites: set[str], max_examples: int = 25
) -> list[dict[str, Any]]:
    if profile == "cpu":
        return build_cpu_plan(suites, max_examples=max_examples)

    plan: list[dict[str, Any]] = []
    if "exp1" in suites:
        plan.extend(build_exp1_gpu_plan(profile))
    elif "exp1b_tiering" in suites:
        plan.extend(build_exp1b_tiering_plan(profile))
    if "exp2" in suites or "exp2b" in suites:
        plan.extend(build_exp2_gpu_plan(profile))
    if "exp3" in suites:
        plan.extend(build_exp3_gpu_plan(profile))
    elif "exp3b" in suites:
        plan.extend(build_exp3b_l4_plan())
    elif "exp3c" in suites:
        plan.append(
            {
                "case_id": "exp3c_cpu_contract_scan",
                "suite": "exp3_arch_blindspot",
                "command": python_module_cmd(
                    "hunt.r2.layer3_suites.exp3_arch_blindspot",
                    "--mode",
                    "exp3c",
                ),
                "timeout_s": 180,
                "env": {},
            }
        )
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description="vLLM Round 2 Wave 1 Unified Runner")
    parser.add_argument(
        "--profile",
        choices=["cpu", "a100", "l4", "auto"],
        default="auto",
    )
    parser.add_argument(
        "--suites",
        type=str,
        default="all",
        help="Comma-separated subset of exp1,exp2,exp3 or 'all'",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/vllm-r2-wave1-out"),
    )
    parser.add_argument("--time-budget-min", type=float, default=40.0)
    parser.add_argument("--max-examples", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    probe = probe_system()
    profile = detect_profile(probe) if args.profile == "auto" else args.profile
    if args.suites.strip().lower() == "all":
        suites = {"exp1", "exp2", "exp3"}
    else:
        suites = {s.strip().lower() for s in args.suites.split(",") if s.strip()}

    plan = build_plan(profile, suites, max_examples=args.max_examples)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / "results.jsonl"

    if args.dry_run:
        print(
            json.dumps(
                {
                    "profile": profile,
                    "suites": sorted(suites),
                    "total_cases": len(plan),
                    "cases": [c["case_id"] for c in plan],
                },
                indent=2,
            )
        )
        return 0

    completed = load_completed_case_ids(jsonl_path) if args.resume else set()
    deadline = time.monotonic() + args.time_budget_min * 60.0

    print(
        f"[run_wave1] profile={profile} suites={sorted(suites)} "
        f"planned={len(plan)} already_done={len(completed)} "
        f"budget={args.time_budget_min}min out={args.out_dir}",
        flush=True,
    )

    for idx, spec in enumerate(plan, start=1):
        cid = spec["case_id"]
        if cid in completed:
            print(f"[run_wave1] [{idx}/{len(plan)}] SKIP (resumed): {cid}", flush=True)
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 15.0:
            print(
                f"[run_wave1] Time budget exhausted ({args.time_budget_min}m); "
                f"stopping before {cid}",
                flush=True,
            )
            break

        timeout_s = min(int(spec.get("timeout_s", 210)), max(30, int(remaining)))
        print(
            f"[run_wave1] [{idx}/{len(plan)}] RUN {cid} (timeout={timeout_s}s)...",
            flush=True,
        )
        rec = run_isolated_case(
            case_id=cid,
            suite=spec["suite"],
            command=spec["command"],
            jsonl_path=jsonl_path,
            timeout_s=timeout_s,
            env_overrides=spec.get("env"),
            meta=spec.get("meta"),
            cleanup_shm=bool(spec.get("cleanup_shm", False)),
        )
        print(
            f"[run_wave1] [{idx}/{len(plan)}] {cid} -> {rec.status} "
            f"(rc={rec.exit_code}, {rec.duration_s}s)",
            flush=True,
        )

    summary = build_summary_bundle(
        jsonl_path=jsonl_path,
        out_dir=args.out_dir,
        env_info={"profile": profile, "probe": probe},
    )
    print(
        f"[run_wave1] DONE. total={summary['total_cases']} "
        f"status={summary['counts_by_status']} tiers={summary['counts_by_tier']} "
        f"summary={args.out_dir / 'summary.md'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
