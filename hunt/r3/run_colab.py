# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-click Colab Pro+ runner for vLLM Round 3 GPU bug hunting.

Usage:
  # Full 15-min GPU sweep on L4 or A100 (precompiled wheel + overlay, 0 build):
  python -m hunt.r3.run_colab --gpu l4 --budget-min 15 --suite all

  # Targeted 3-min sweep (Exp5 recent seams + LoRA + Lifecycle):
  python -m hunt.r3.run_colab --gpu l4 --budget-min 5 --suite targeted

  # Offline self-check on Mac CPU (0 GPU):
  python -m hunt.r3.run_colab --offline-self-check
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from hunt.r3.common import CaseResult, probe_gpu, run_isolated_case
from hunt.r3.radar import (
    classify_finding,
    extract_vllm_files_from_text,
    load_radar,
)


def _mod_cmd(module: str, *extra: str) -> list[str]:
    return [sys.executable, "-m", module, *extra]


def build_plan(gpu_profile: str, suite_arg: str) -> list[dict[str, Any]]:
    """Build ordered, budget-conscious GPU execution plan."""
    if suite_arg == "all":
        selected = {"exp1", "exp2", "exp3", "exp4", "exp5"}
    elif suite_arg == "targeted":
        selected = {"exp5", "exp3", "exp1"}
    else:
        selected = {s.strip() for s in suite_arg.split(",") if s.strip()}

    cases: list[dict[str, Any]] = []

    # Exp5 runs FIRST: ultra-fast (5-20s each), highest TIER_S signal!
    if "exp5" in selected:
        for seam in ("lora_async_3d", "flashinfer_softmax", "lora_version_hash"):
            cases.append(
                {
                    "case_id": f"exp5_{seam}",
                    "suite": "exp5_recent_seams",
                    "command": _mod_cmd("hunt.r3.exp5_recent_seams", "--seam", seam),
                    "timeout_s": 90,
                    "env": {},
                }
            )

    # Exp3: LoRA x CUDA Graph / Prefix Caching / Mixed Batch
    if "exp3" in selected:
        cases.append(
            {
                "case_id": "exp3_lora_mixed_cg_diff",
                "suite": "exp3_lora_gpu_diff",
                "command": _mod_cmd("hunt.r3.exp3_lora_gpu_diff"),
                "timeout_s": 150,
                "env": {},
            }
        )

    # Exp1: Engine lifecycle stateful adversarial sequences
    if "exp1" in selected:
        cases.append(
            {
                "case_id": "exp1_sleep_wake_cycles",
                "suite": "exp1_lifecycle_gpu",
                "command": _mod_cmd(
                    "hunt.r3.exp1_lifecycle_gpu", "--mode", "sleep_wake"
                ),
                "timeout_s": 150,
                "env": {},
            }
        )
        cases.append(
            {
                "case_id": "exp1_async_pause_abort",
                "suite": "exp1_lifecycle_gpu",
                "command": _mod_cmd(
                    "hunt.r3.exp1_lifecycle_gpu", "--mode", "async_pause_abort"
                ),
                "timeout_s": 150,
                "env": {},
            }
        )

    # Exp2: KV cache dtype x CUDA Graph differential & padding-row pollution
    if "exp2" in selected:
        kv_matrix = [
            ("fp8_e4m3", "FULL_AND_PIECEWISE"),
            ("fp8_e5m2", "FULL"),
            ("turboquant_k8v4", "FULL_AND_PIECEWISE"),
        ]
        if gpu_profile == "a100":
            kv_matrix.append(("turboquant_4bit_nc", "FULL"))
        for kv_dtype, cg_mode in kv_matrix:
            cases.append(
                {
                    "case_id": f"exp2_{kv_dtype}_{cg_mode.lower()}",
                    "suite": "exp2_kv_cudagraph_diff",
                    "command": _mod_cmd(
                        "hunt.r3.exp2_kv_cudagraph_diff",
                        "--kv-dtype",
                        kv_dtype,
                        "--cg-mode",
                        cg_mode,
                    ),
                    "timeout_s": 150,
                    "env": {},
                }
            )

    # Exp4: V1 Pooling / Embedding / Reranker GPU differential
    if "exp4" in selected:
        for mode in ("embed", "rerank"):
            cases.append(
                {
                    "case_id": f"exp4_pooling_{mode}",
                    "suite": "exp4_pooling_gpu",
                    "command": _mod_cmd("hunt.r3.exp4_pooling_gpu", "--mode", mode),
                    "timeout_s": 120,
                    "env": {},
                }
            )

    return cases


def render_summary_md(
    probe: dict[str, Any], results: list[CaseResult], elapsed_s: float
) -> str:
    counts = {"passed": 0, "failed": 0, "timeout": 0, "skipped": 0}
    tier_s: list[CaseResult] = []
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
        if r.status == "failed" and r.triage.get("tier") == "TIER_S":
            tier_s.append(r)

    lines = [
        "# vLLM Round 3 GPU Hunt Summary",
        "",
        (
            f"- **GPU**: {probe.get('gpu_name')} "
            f"({probe.get('sm')}, {probe.get('vram_gb')} GB)"
        ),
        f"- **Torch / vLLM**: {probe.get('torch')} / {probe.get('vllm')}",
        f"- **Elapsed**: {elapsed_s:.1f}s",
        f"- **Counts**: {counts}",
        f"- **TIER_S zero-collision findings**: {len(tier_s)}",
        "",
        "| Case | Suite | Status | Time (s) | Tier | Summary |",
        "|---|---|---|---:|---|---|",
    ]
    for r in results:
        tier = r.triage.get("tier", "-") if r.status == "failed" else "-"
        summary = (r.error_summary or json.dumps(r.metrics))[:100].replace("|", "/")
        lines.append(
            f"| `{r.case_id}` | `{r.suite}` | **{r.status}** "
            f"| {r.duration_s:.1f} | {tier} | {summary} |"
        )

    if tier_s:
        lines.extend(
            ["", "## TIER_S Findings (Zero-Collision, <=120 LOC Candidate)", ""]
        )
        for r in tier_s:
            lines.append(f"### `{r.case_id}`")
            lines.append(f"- **Error**: `{r.error_summary}`")
            lines.append(f"- **Touched files**: `{r.triage.get('touched_files')}`")
            lines.append(f"- **Repro**: `{r.repro_path}`")
            lines.append("")
    return "\n".join(lines) + "\n"


def run_offline_self_check() -> int:
    """Verify all modules import cleanly, plan builds, and radar classifier works."""
    import importlib

    modules = [
        "hunt.r3.radar",
        "hunt.r3.common",
        "hunt.r3.exp1_lifecycle_gpu",
        "hunt.r3.exp2_kv_cudagraph_diff",
        "hunt.r3.exp3_lora_gpu_diff",
        "hunt.r3.exp4_pooling_gpu",
        "hunt.r3.exp5_recent_seams",
        "hunt.r3.run_colab",
    ]
    for mod in modules:
        importlib.import_module(mod)

    radar = load_radar()
    assert radar.get("open_pr_files"), "radar.json missing open_pr_files"

    # Verify zero-collision classification on our static bug target
    t_zero = classify_finding(["vllm/lora/layers/base_linear.py"], radar, est_loc=2)
    assert t_zero["tier"] == "TIER_S", f"Expected TIER_S, got {t_zero}"

    # Verify collision degradation on a file with open PRs
    sample_coll_file = next(iter(radar["open_pr_files"].keys()))
    t_coll = classify_finding([sample_coll_file], radar, est_loc=10)
    assert t_coll["tier"] == "COLLISION_DEGRADED", (
        f"Expected COLLISION_DEGRADED, got {t_coll}"
    )

    plan_l4 = build_plan("l4", "all")
    plan_a100 = build_plan("a100", "all")
    assert len(plan_l4) >= 10 and len(plan_a100) >= 11

    print(
        f"[OFFLINE SELF-CHECK PASS] {len(modules)} modules imported, "
        f"radar indexed {len(radar['open_pr_files'])} open-PR files, "
        f"L4 plan={len(plan_l4)} cases, A100 plan={len(plan_a100)} cases."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="vLLM Round 3 Colab GPU Runner")
    parser.add_argument("--gpu", choices=["l4", "a100", "auto"], default="auto")
    parser.add_argument("--budget-min", type=float, default=15.0)
    parser.add_argument("--suite", default="all")
    parser.add_argument("--out-dir", default="/tmp/vllm-r3-out")
    parser.add_argument("--offline-self-check", action="store_true")
    args = parser.parse_args()

    if args.offline_self_check:
        return run_offline_self_check()

    probe = probe_gpu()
    gpu_profile = probe["profile"] if args.gpu == "auto" else args.gpu
    radar = load_radar()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repro_dir = out_dir / "repros"
    jsonl_path = out_dir / "results.jsonl"

    plan = build_plan(gpu_profile, args.suite)
    deadline = time.monotonic() + args.budget_min * 60.0
    t0 = time.monotonic()
    results: list[CaseResult] = []

    print(
        f"=== vLLM R3 Runner | profile={gpu_profile} | cases={len(plan)} | "
        f"budget={args.budget_min}m ===",
        flush=True,
    )
    for item in plan:
        remaining = deadline - time.monotonic()
        if remaining < 25.0:
            print(
                f"[BUDGET] Stopping before {item['case_id']} ({remaining:.1f}s left)",
                flush=True,
            )
            break
        timeout_s = min(int(item["timeout_s"]), max(30, int(remaining - 5)))
        print(f"--> Running {item['case_id']} (timeout={timeout_s}s)...", flush=True)
        res = run_isolated_case(
            case_id=item["case_id"],
            suite=item["suite"],
            command=item["command"],
            timeout_s=timeout_s,
            env_overrides=item["env"],
            repro_dir=repro_dir,
            cooldown_on_fail_s=2.0,
        )
        if res.status == "failed":
            tb_files = extract_vllm_files_from_text(
                res.stderr_tail + "\n" + res.stdout_tail
            )
            touched = list(dict.fromkeys([*res.touched_files, *tb_files]))
            res.triage = classify_finding(touched, radar)
        results.append(res)
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(res.to_dict()) + "\n")
        print(
            f"    [{res.status.upper()}] {res.duration_s:.1f}s "
            f"tier={res.triage.get('tier', '-')} {res.error_summary[:100]}",
            flush=True,
        )

    elapsed = time.monotonic() - t0
    summary_md = render_summary_md(probe, results, elapsed)
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    print(f"\nWrote {out_dir / 'summary.md'} and {jsonl_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
