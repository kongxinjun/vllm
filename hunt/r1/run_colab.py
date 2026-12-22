# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Colab / CPU one-click entrypoint for vLLM Round 1 three-in-one fuzzing framework.

Usage:
    python3 -m hunt.r1.run_colab --suite all --out /tmp/vllm-r1-report.json --max-examples 80
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def _configure_cpu_fallback() -> None:
    """Ensure pure-CPU environments don't fail on CUDA platform detection."""
    if "VLLM_TARGET_DEVICE" not in os.environ:
        try:
            import torch

            if not torch.cuda.is_available():
                os.environ["VLLM_TARGET_DEVICE"] = "cpu"
        except Exception:
            os.environ["VLLM_TARGET_DEVICE"] = "cpu"


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _collect_env() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "git_commit": _git_commit(),
        "VLLM_TARGET_DEVICE": os.environ.get("VLLM_TARGET_DEVICE", ""),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
    except Exception as e:
        info["torch"] = f"unavailable ({e})"
    try:
        import vllm

        info["vllm_version"] = getattr(vllm, "__version__", "unknown")
        info["vllm_file"] = getattr(vllm, "__file__", "unknown")
    except Exception as e:
        info["vllm_version"] = f"import_error ({e})"
    return info


def _run_one_suite(suite_name: str, max_examples: int) -> dict[str, Any]:
    from hunt.r1 import Finding, SuiteReport

    print(
        f"\n>>> [hunt.r1] Running suite: {suite_name} (max_examples={max_examples})",
        flush=True,
    )
    t0 = time.monotonic()
    try:
        if suite_name == "multimodal":
            from hunt.r1 import multimodal_fuzz

            rep = multimodal_fuzz.run_suite(max_examples=max_examples)
        elif suite_name == "kv_offload":
            from hunt.r1 import kv_offload_sm

            rep = kv_offload_sm.run_suite(max_examples=max_examples)
        elif suite_name == "parser":
            from hunt.r1 import parser_diff_fuzz

            rep = parser_diff_fuzz.run_suite(max_examples=max_examples)
        else:
            raise ValueError(f"Unknown suite: {suite_name}")
        out = rep.to_dict()
    except Exception as e:
        rep = SuiteReport(
            suite=suite_name,
            cases_run=1,
            cases_failed=1,
            duration_s=time.monotonic() - t0,
            findings=[
                Finding(
                    suite=suite_name,
                    target=f"suite.{suite_name}",
                    category="import_or_fatal_error",
                    summary=f"{type(e).__name__}: {e}",
                    repro_input={},
                    traceback=traceback.format_exc(),
                )
            ],
        )
        out = rep.to_dict()

    print(
        f"<<< [hunt.r1] Finished {suite_name}: "
        f"run={out['cases_run']} pass={out['cases_passed']} "
        f"fail={out['cases_failed']} skip={out['cases_skipped']} "
        f"({out['duration_s']}s)",
        flush=True,
    )
    return out


def _print_summary(report: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("vLLM Round 1 Hunt Summary")
    print("=" * 78)
    env = report["env"]
    print(
        f"Python={env.get('python')} | torch={env.get('torch')} | "
        f"CUDA={env.get('cuda_available')} | git={env.get('git_commit')}"
    )
    print("-" * 78)
    print(
        f"{'Suite':<14} {'Run':>6} {'Pass':>6} {'Fail':>6} {'Skip':>6} {'Time(s)':>9}"
    )
    print("-" * 78)
    total_fail = 0
    for s in report["suites"]:
        total_fail += s["cases_failed"]
        print(
            f"{s['suite']:<14} {s['cases_run']:>6} {s['cases_passed']:>6} "
            f"{s['cases_failed']:>6} {s['cases_skipped']:>6} {s['duration_s']:>9.2f}"
        )
    print("-" * 78)
    if total_fail:
        print(f"\nTop Findings ({total_fail} total):")
        shown = 0
        for s in report["suites"]:
            for f in s["findings"]:
                shown += 1
                if shown > 30:
                    print(f"  ... ({total_fail - 30} more in JSON report)")
                    break
                pr_hint = (
                    f" [PR hints: {f['overlap_pr_hints']}]"
                    if f.get("overlap_pr_hints")
                    else ""
                )
                print(
                    f"  [{f['suite']}] {f['target']} ({f['category']}): "
                    f"{f['summary'][:120]}{pr_hint}"
                )
            if shown > 30:
                break
    else:
        print("\nNo failures recorded.")
    print("=" * 78)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="vLLM Round 1 three-in-one adversarial/fault-injection runner"
    )
    parser.add_argument(
        "--suite",
        choices=("all", "multimodal", "kv_offload", "parser"),
        default="all",
        help="Which suite(s) to execute",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="/tmp/vllm-r1-report.json",
        help="Output JSON report path",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=80,
        help="Max Hypothesis examples per suite",
    )
    args = parser.parse_args(argv)

    _configure_cpu_fallback()
    env = _collect_env()
    print(f"[hunt.r1] Environment: {json.dumps(env)}", flush=True)

    suites = (
        ["multimodal", "kv_offload", "parser"] if args.suite == "all" else [args.suite]
    )
    results = [_run_one_suite(s, args.max_examples) for s in suites]

    full_report = {
        "env": env,
        "max_examples": args.max_examples,
        "suites": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(full_report, indent=2, default=str), encoding="utf-8"
    )
    _print_summary(full_report)
    print(f"\n[hunt.r1] Full JSON report written to: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
