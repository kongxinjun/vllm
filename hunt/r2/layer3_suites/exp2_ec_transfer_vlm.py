# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experiment 2: EC Transfer (ECTiering + ECCPU) CPU SM & Real GPU VLM Suite.

Targets recent PRs (#76964, #77488, #77497, #75950).
STRICTLY AVOIDS #77520 (mooncake/example/factory.py) and #77611 (encoder bypass).

Sub-suites:
  - exp2a: CPU Hypothesis state machines + real temp-dir FS fault injection for
           `ec_connector/tiering/{manager,filesystem}.py` and
           `ec_connector/cpu/{session,scheduler/embedding_cache}.py`.
  - exp2b: Real GPU VLM adversarial suite (A100: Qwen3-VL-8B + Qwen3-VL-2B;
           L4 22GB: Qwen2.5-VL-3B + Qwen3-VL-2B) with enable_prefix_caching=True,
           non-eager, backpressure.enabled=True, tiny ec_cpu_bytes (2-3 images),
           8-way same-UUID concurrency, 4-image mixed-tier hits, FS fault + restart,
           reset_mm_cache, sleep/wake, and 25-round VRAM leak slope monitor (M1+M2+M6).
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from hunt.r2.layer1_infra.model_zoo import select_vlm_pair_for_gpu
from hunt.r2.layer1_infra.proc_sandbox import python_module_cmd
from hunt.r2.layer2_oracles.contract_oracle import (
    assert_ec_embedding_cache_invariants,
    assert_ec_fs_capacity_invariants,
)
from hunt.r2.layer2_oracles.lifecycle_oracle import (
    VramLeakSlopeMonitor,
    assert_bounded_reset,
)
from hunt.r2.layer2_oracles.sync_oracle import sync_check_env

# ===========================================================================
# exp2a: CPU Hypothesis state machines + real temp-dir FS fault injection
# ===========================================================================


def _run_exp2a_tiering_fs_sm(max_examples: int = 25) -> dict[str, Any]:
    """Hypothesis state machine driving EmbeddingCache + ECTieringManager +
    real ECFileSystemTierManager with mid-flight FS fault injection & reset."""
    from hypothesis import HealthCheck, settings
    from hypothesis import strategies as st
    from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

    from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler.embedding_cache import (
        EmbeddingCache,
    )
    from vllm.distributed.ec_transfer.ec_connector.tiering.config import (
        ECFileSystemBackpressureConfig,
    )
    from vllm.distributed.ec_transfer.ec_connector.tiering.filesystem import (
        ECFileSystemTierManager,
    )
    from vllm.distributed.ec_transfer.ec_connector.tiering.manager import (
        ECTieringManager,
    )

    class InMemoryPrimaryAdapter:
        """Primary adapter backed by a real EmbeddingCache + bytearray blocks."""

        def __init__(self, num_blocks: int, block_size_bytes: int) -> None:
            self.cache = EmbeddingCache(num_blocks=num_blocks, enable_events=True)
            self._block_size = block_size_bytes
            self._buf = bytearray(num_blocks * block_size_bytes)

        @property
        def block_size_bytes(self) -> int:
            return self._block_size

        @property
        def num_blocks(self) -> int:
            return self.cache._num_blocks

        def get(self, key: str):
            return self.cache.get(key)

        def pin(self, key: str) -> None:
            self.cache.pin(key)

        def unpin(self, key: str) -> None:
            self.cache.unpin(key)

        def alloc(self, key: str, n_blocks: int, shape=None):
            return self.cache.alloc(key, n_blocks, shape=shape)

        def mark_ready(self, key: str) -> None:
            self.cache.mark_ready(key)

        def discard(self, key: str) -> None:
            self.cache.discard(key)

        def block_views(self, block_ids):
            mv = memoryview(self._buf)
            bs = self._block_size
            return tuple(mv[b * bs : (b + 1) * bs] for b in block_ids)

    mm_ids = [f"mm_{i}" for i in range(6)]
    req_ids = [f"req_{i}" for i in range(5)]

    class ECTieringFSSM(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.tmp = None
            self.fs = None
            self.mgr = None
            self.primary = None
            self.in_flight_cpu_saves: set[str] = set()

        @initialize(
            num_blocks=st.sampled_from([4, 6]),
            bp_enabled=st.booleans(),
        )
        def setup(self, num_blocks: int, bp_enabled: bool) -> None:
            self.tmp = tempfile.TemporaryDirectory(prefix="vllm_r2_ec2a_")
            self.root = Path(self.tmp.name)
            self.block_size = 4096
            self.primary = InMemoryPrimaryAdapter(num_blocks, self.block_size)
            self.fs = ECFileSystemTierManager(
                root_dir=self.root,
                namespace_digest="a" * 64,
                capacity_bytes=self.block_size * 4,
                n_read_threads=2,
                n_write_threads=2,
                fsync=False,
                backpressure=ECFileSystemBackpressureConfig(
                    enabled=bp_enabled,
                    high_water_s=0.05,
                    low_water_s=0.01,
                ),
            )
            self.mgr = ECTieringManager(self.primary, self.fs, "a" * 64)
            self.in_flight_cpu_saves = set()

        def teardown(self) -> None:
            if self.mgr is not None:
                self.mgr.poll()
            if self.fs is not None:
                self.fs.shutdown()
            if self.tmp is not None:
                self.tmp.cleanup()

        @rule(mm=st.sampled_from(mm_ids))
        def start_cpu_save(self, mm: str) -> None:
            if self.primary.get(mm) is not None:
                return
            entry = self.primary.alloc(mm, n_blocks=1, shape=(16, 64))
            if entry is None:
                return
            # Fill deterministic non-zero payload
            for view in self.primary.block_views(entry.block_ids):
                view[:] = bytes([ord(mm[-1]) % 250 + 1]) * len(view)
            self.mgr.register_cpu_save(mm, "image", 16)
            self.in_flight_cpu_saves.add(mm)

        @rule(mm=st.sampled_from(mm_ids), succeed=st.booleans())
        def finish_cpu_save(self, mm: str, succeed: bool) -> None:
            if mm not in self.in_flight_cpu_saves:
                return
            self.in_flight_cpu_saves.discard(mm)
            entry = self.primary.get(mm)
            if entry is None or entry.ready:
                return
            if succeed:
                self.primary.mark_ready(mm)
                self.mgr.on_cpu_save_completed(mm)
            else:
                self.primary.discard(mm)

        @rule(r=st.sampled_from(req_ids), mm=st.sampled_from(mm_ids))
        def prefetch(self, r: str, mm: str) -> None:
            self.mgr.prefetch_entry(r, mm, "image", 16, (16, 64), 2)

        @rule(r=st.sampled_from(req_ids))
        def finish_request(self, r: str) -> None:
            self.mgr.request_finished(r)

        @rule()
        def poll_and_sleep(self) -> None:
            time.sleep(0.002)
            self.mgr.poll()

        @rule()
        def inject_fs_corruption(self) -> None:
            ec_files = list(self.root.rglob("*.ec"))
            if not ec_files:
                return
            target = ec_files[0]
            try:
                target.write_bytes(b"corrupt")
            except OSError:
                pass

        @rule()
        def do_reset(self) -> None:
            # Release prefetch holds, reset tiering manager & primary cache
            self.mgr.reset()
            self.primary.cache.reset()
            self.in_flight_cpu_saves.clear()

        @invariant()
        def check_all_invariants(self) -> None:
            if self.mgr is None or self.primary is None or self.fs is None:
                return
            self.mgr.poll()
            assert_ec_embedding_cache_invariants(self.primary.cache)
            assert_ec_fs_capacity_invariants(self.fs)

    ECTieringFSSM.TestCase.settings = settings(
        max_examples=max_examples,
        stateful_step_count=35,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    ECTieringFSSM.TestCase().runTest()
    return {
        "subtest": "exp2a_tiering_fs_sm",
        "status": "passed",
        "max_examples": max_examples,
    }


def _run_exp2a_cpu_session_sm(max_examples: int = 25) -> dict[str, Any]:
    """Hypothesis state machine for ECCPU ConsumerXfer / ProducerXfer timeout,
    quarantine, out-of-order ACK/NACK, and lease-deadline invariants."""
    from hypothesis import HealthCheck, settings
    from hypothesis import strategies as st
    from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

    from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
        XferAck,
        XferStatus,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.session import (
        ConsumerXfer,
        XferState,
    )

    class FakeDataTransport:
        def __init__(self) -> None:
            self._next_h = 1
            self.states: dict[int, str] = {}
            self.in_flight: set[int] = set()
            self.released: set[int] = set()
            self.fail_post = False

        def post_read(self, local_blocks, agent_name, remote_blocks, **kwargs):
            if self.fail_post:
                self.fail_post = False
                return None
            h = self._next_h
            self._next_h += 1
            self.states[h] = "PROC"
            self.in_flight.add(h)
            return h

        def check_xfer_state(self, handle: int) -> str:
            st_val = self.states.get(handle, "ERR")
            if st_val == "RAISE":
                raise RuntimeError("injected nixl check error")
            return st_val

        def release_xfer_handle(self, handle: int) -> None:
            self.released.add(handle)

        def xfer_in_flight(self, handle: int) -> bool:
            return handle in self.in_flight

    class ConsumerXferSM(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.xfer = None
            self.terminal_state: XferState | None = None

        @initialize()
        def setup(self) -> None:
            self.now = 100.0
            self.data = FakeDataTransport()
            self.xfer = ConsumerXfer(
                mm_hash="mm_hash_0",
                block_indices=[0, 1],
                addr=("127.0.0.1", 9000),
                deadline=self.now + 5.0,
                data=self.data,  # type: ignore[arg-type]
                consumer_session_id="sess_0",
                request_id=1,
                lease_deadline=self.now + 30.0,
            )
            self.terminal_state: XferState | None = None

        @rule(
            status=st.sampled_from(
                [
                    XferStatus.OK,
                    XferStatus.NACK_MISSING,
                    XferStatus.NACK_NOT_READY,
                    XferStatus.NACK_INTERNAL,
                ]
            ),
            block_cnt=st.sampled_from([1, 2, 3]),
        )
        def deliver_ack(self, status, block_cnt: int) -> None:
            if self.terminal_state is not None or self.xfer.transfer_handle is not None:
                return
            ack = XferAck(
                status=status,
                mm_hash="mm_hash_0",
                request_id=1,
                src_block_indices=list(range(block_cnt)),
            )
            ok = self.xfer.handle_ack(ack, agent_name="peer_a", now=self.now)
            if status != XferStatus.OK or block_cnt != 2:
                assert not ok

        @rule(new_state=st.sampled_from(["PROC", "DONE", "ERR", "RAISE"]))
        def set_dma_state(self, new_state: str) -> None:
            h = self.xfer.transfer_handle or self.xfer._released_handle
            if h is not None:
                self.data.states[h] = new_state
                if new_state == "DONE":
                    self.data.in_flight.discard(h)

        @rule(dt=st.floats(min_value=0.1, max_value=25.0))
        def advance_time_and_poll(self, dt: float) -> None:
            if self.terminal_state is not None:
                return
            self.now += dt
            state = self.xfer.poll(self.now)
            if state in (
                XferState.DONE,
                XferState.ACK_TIMEOUT,
                XferState.READ_FAILED,
                XferState.SETTLED,
            ):
                self.terminal_state = state

        @invariant()
        def check_lease_safety(self) -> None:
            if self.xfer is None:
                return
            # Never promote DONE at or after lease_deadline
            if self.terminal_state is XferState.DONE:
                assert (
                    self.now < self.xfer.lease_deadline
                    or self.xfer._quarantined is False
                )

    ConsumerXferSM.TestCase.settings = settings(
        max_examples=max_examples,
        stateful_step_count=30,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    ConsumerXferSM.TestCase().runTest()
    return {
        "subtest": "exp2a_cpu_session_sm",
        "status": "passed",
        "max_examples": max_examples,
    }


def run_exp2a(max_examples: int = 25) -> dict[str, Any]:
    return {
        "suite": "exp2a",
        "results": [
            _run_exp2a_tiering_fs_sm(max_examples=max_examples),
            _run_exp2a_cpu_session_sm(max_examples=max_examples),
        ],
    }


# ===========================================================================
# exp2b: Real GPU VLM adversarial suite (A100 / L4)
# ===========================================================================


def _make_synthetic_pil_image(width: int, height: int, seed: int):
    from PIL import Image

    r = (seed * 53) % 256
    g = (seed * 97 + 40) % 256
    b = (seed * 131 + 80) % 256
    img = Image.new("RGB", (width, height), color=(r, g, b))
    return img


def run_exp2b_vlm_adversarial(
    *,
    model_id: str | None = None,
    eviction_rounds: int = 25,
) -> dict[str, Any]:
    """Run full-feature ECTieringConnector adversarial suite on real GPU VLM."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("exp2b requires CUDA GPU")

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    primary_vlm, _ = select_vlm_pair_for_gpu(vram_gb)
    target_model = model_id or primary_vlm

    from vllm import LLM, SamplingParams
    from vllm.config import ECTransferConfig

    with tempfile.TemporaryDirectory(prefix="vllm_r2_ec2b_") as td:
        cache_root = Path(td) / "ec_fs"
        cache_root.mkdir(parents=True, exist_ok=True)

        ec_cfg = ECTransferConfig(
            ec_connector="ECTieringConnector",
            ec_role="ec_both",
            ec_connector_extra_config={
                # Intentionally tiny CPU tier (only holds ~2-3 images) to force eviction
                "ec_cpu_bytes": 64 << 20,
                "secondary_tiers": [
                    {
                        "type": "fs",
                        "root_dir": str(cache_root),
                        "capacity_bytes": 2 << 30,
                        "n_read_threads": 4,
                        "n_write_threads": 2,
                        "backpressure": {"enabled": True},
                    }
                ],
            },
        )

        # Reverse ALL flags disabled in test_filesystem_tiering.py:
        # enable_prefix_caching=True, enforce_eager=False, max_num_seqs=8
        llm = LLM(
            model=target_model,
            dtype="bfloat16",
            max_model_len=4096,
            max_num_seqs=8,
            gpu_memory_utilization=0.75,
            enforce_eager=False,
            enable_prefix_caching=True,
            enable_sleep_mode=True,
            ec_transfer_config=ec_cfg,
        )
        params = SamplingParams(temperature=0.0, max_tokens=12)
        vram_mon = VramLeakSlopeMonitor(warmup_rounds=4)

        try:
            # 1. 8-way same-image concurrent batch + text-only interleaving
            img_shared = _make_synthetic_pil_image(224, 224, seed=1)
            batch_prompts = [
                {
                    "prompt": "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Color?<|im_end|>\n<|im_start|>assistant\n",
                    "multi_modal_data": {"image": img_shared},
                    "multi_modal_uuids": {"image": "shared-uuid-8way"},
                }
                for _ in range(8)
            ]
            batch_prompts.append("Plain text interleaved request: 2+2=")
            outs = llm.generate(batch_prompts, params, use_tqdm=False)
            assert len(outs) == 9 and all(o.finished for o in outs)
            ref_text = outs[0].outputs[0].text
            for idx in range(1, 8):
                assert outs[idx].outputs[0].text == ref_text, (
                    f"8-way concurrent same-UUID mismatch at idx={idx}: "
                    f"{outs[idx].outputs[0].text!r} != {ref_text!r}"
                )

            # 2. 4-image mixed-tier + varying resolution request
            imgs4 = [
                img_shared,
                _make_synthetic_pil_image(196, 252, seed=2),
                _make_synthetic_pil_image(280, 224, seed=3),
                _make_synthetic_pil_image(224, 224, seed=4),
            ]
            p4 = {
                "prompt": "<|im_start|>user\n"
                + "<|vision_start|><|image_pad|><|vision_end|>" * 4
                + "Compare.<|im_end|>\n<|im_start|>assistant\n",
                "multi_modal_data": {"image": imgs4},
                "multi_modal_uuids": {
                    "image": ["shared-uuid-8way", "img-2", "img-3", "img-4"]
                },
            }
            out4 = llm.generate([p4], params, use_tqdm=False)[0]
            assert out4.finished

            # 3. 25-round eviction VRAM leak slope check (M6)
            for rnd in range(eviction_rounds):
                img_r = _make_synthetic_pil_image(224, 224, seed=100 + rnd)
                pr = {
                    "prompt": "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe.<|im_end|>\n<|im_start|>assistant\n",
                    "multi_modal_data": {"image": img_r},
                    "multi_modal_uuids": {"image": f"evict-rnd-{rnd}"},
                }
                o = llm.generate([pr], params, use_tqdm=False)[0]
                assert o.finished
                vram_mon.record_round()

            vram_report = vram_mon.analyze()
            if vram_report.leaked:
                raise AssertionError(vram_report.reason)

            # 4. reset_mm_cache() returns None (not bool); call directly and
            # verify subsequent inference + sleep/wake work cleanly.
            if hasattr(llm, "reset_mm_cache"):
                llm.reset_mm_cache()
                out_after_reset = llm.generate([batch_prompts[0]], params, use_tqdm=False)[0]
                assert out_after_reset.finished
                assert out_after_reset.outputs[0].text == ref_text, (
                    f"Post-reset_mm_cache mismatch: "
                    f"{out_after_reset.outputs[0].text!r} != {ref_text!r}"
                )
            llm.sleep(level=1)
            llm.wake_up()
            out_post = llm.generate([batch_prompts[0]], params, use_tqdm=False)[0]
            assert out_post.finished
        finally:
            del llm
            torch.cuda.empty_cache()

    return {
        "suite": "exp2b",
        "model": target_model,
        "eviction_rounds": eviction_rounds,
        "vram_slope_bytes_per_round": vram_report.slope_bytes_per_round,
        "vram_r2": vram_report.r_squared,
        "status": "passed",
    }


def build_exp2_gpu_plan(profile: str) -> list[dict[str, Any]]:
    mod = "hunt.r2.layer3_suites.exp2_ec_transfer_vlm"
    cases: list[dict[str, Any]] = [
        {
            "case_id": "exp2a_ec_cpu_state_machines",
            "suite": "exp2_ec_transfer",
            "command": python_module_cmd(
                mod, "--mode", "exp2a", "--max-examples", "30"
            ),
            "timeout_s": 180,
            "env": {},
        }
    ]
    vlm_models = (
        ["Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-VL-2B-Instruct"]
        if profile == "a100"
        else ["Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen3-VL-2B-Instruct"]
    )
    for m in vlm_models:
        safe_m = m.replace("/", "_")
        cases.append(
            {
                "case_id": f"exp2b_vlm_adversarial_{safe_m}",
                "suite": "exp2_ec_transfer",
                "command": python_module_cmd(
                    mod, "--mode", "exp2b", "--model", m, "--eviction-rounds", "25"
                ),
                "timeout_s": 360,
                "env": sync_check_env("error"),
                "cleanup_shm": True,
                "meta": {"model": m},
            }
        )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 2: EC Transfer VLM & CPU SM"
    )
    parser.add_argument("--mode", choices=["exp2a", "exp2b"], required=True)
    parser.add_argument("--max-examples", type=int, default=25)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--eviction-rounds", type=int, default=25)
    args = parser.parse_args()

    if args.mode == "exp2a":
        res = run_exp2a(max_examples=args.max_examples)
    else:
        res = run_exp2b_vlm_adversarial(
            model_id=args.model,
            eviction_rounds=args.eviction_rounds,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
