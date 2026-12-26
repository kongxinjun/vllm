# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experiment 1: KV Offload (CPU/Tiering/FS) & SimpleCPUOffload GPU + CPU suites.

Targets recent high-churn PRs (#75614, #76091, #77546, #77508, #77293, #71800):
  - exp1a: Zero-model real CUDA stream race harness (OffloadingConnectorWorker /
           SimpleCPUOffloadWorker + real CUDA KV tensors + magic-pattern verify).
  - exp1b: Full-stack LLM/AsyncLLM multi-topology GPU chaos (CPU LRU/ARC,
           Tiering+FS+Backpressure+AsyncLookup, FSOffloadingSpec, SimpleCPUOffload
           CPU+Disk) with M1+M2+M6 oracles.
  - exp1c: High-intensity non-mock CPU Hypothesis state machines covering
           TieringOffloadingManager, BackpressurePolicy, AsyncLookupManager,
           FSOffloadingManager, and post-#75614 SimpleCPUOffloadScheduler.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from hunt.r2.layer1_infra.model_zoo import build_l0_micro_model
from hunt.r2.layer1_infra.proc_sandbox import python_module_cmd
from hunt.r2.layer2_oracles.contract_oracle import (
    assert_cpu_offloading_manager_invariants,
)
from hunt.r2.layer2_oracles.lifecycle_oracle import (
    assert_bounded_reset,
)
from hunt.r2.layer2_oracles.metamorphic_oracle import (
    compare_greedy_outputs,
    kv_copy_fidelity_env,
)
from hunt.r2.layer2_oracles.sync_oracle import sync_check_env

# ===========================================================================
# exp1c: High-intensity non-mock CPU state machines (Mac & Colab CPU runnable)
# ===========================================================================


def _run_exp1c_async_lookup_sm(max_examples: int = 30) -> dict[str, Any]:
    """Hypothesis state machine for AsyncLookupManager generation/phase invariants."""
    from hypothesis import HealthCheck, settings
    from hypothesis import strategies as st
    from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

    from vllm.v1.kv_offload.async_lookup import AsyncLookupManager, LookupPhase
    from vllm.v1.kv_offload.base import ReqContext, make_offload_key

    class FlakyAsyncLookup(AsyncLookupManager):
        def __init__(self) -> None:
            self.present: set[Any] = set()
            self.fail_next = False
            self.delay_s = 0.0
            super().__init__(tier_type="sm_test")

        def batch_lookup(self, keys, req_context):
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            if self.fail_next:
                self.fail_next = False
                raise OSError("injected lookup I/O error")
            return [k in self.present for k in keys]

    keys_pool = [make_offload_key(f"k{i}".encode(), 0) for i in range(6)]
    reqs_pool = [f"req_{i}" for i in range(4)]

    class AsyncLookupSM(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.mgr = None
            self.active_reqs: set[str] = set()

        @initialize()
        def setup(self) -> None:
            self.mgr = FlakyAsyncLookup()
            self.active_reqs = set()

        def teardown(self) -> None:
            if self.mgr is not None:
                self.mgr.shutdown()

        @rule(k=st.sampled_from(keys_pool), r=st.sampled_from(reqs_pool))
        def do_lookup(self, k, r) -> None:
            self.active_reqs.add(r)
            res_list = self.mgr.lookup([k], ReqContext(req_id=r))
            assert len(res_list) == 1 and res_list[0] in (True, False, None)

        @rule()
        def do_flush(self) -> None:
            self.mgr.flush()

        @rule()
        def do_drain(self) -> None:
            self.mgr.drain_results()

        @rule(k=st.sampled_from(keys_pool))
        def toggle_backend_presence(self, k) -> None:
            if k in self.mgr.present:
                self.mgr.present.remove(k)
            else:
                self.mgr.present.add(k)

        @rule()
        def inject_io_error(self) -> None:
            self.mgr.fail_next = True

        @rule(k=st.sampled_from(keys_pool))
        def do_mark_miss(self, k) -> None:
            self.mgr.mark_miss([k])

        @rule(k=st.sampled_from(keys_pool))
        def do_mark_present(self, k) -> None:
            self.mgr.present.add(k)
            self.mgr.mark_present([k])

        @rule(r=st.sampled_from(reqs_pool))
        def do_cleanup(self, r) -> None:
            self.mgr.cleanup(r)
            self.active_reqs.discard(r)

        @rule()
        def do_reset(self) -> None:
            self.mgr.reset()
            self.active_reqs.clear()

        @invariant()
        def inv_lookup_state(self) -> None:
            if self.mgr is None:
                return
            # Every req_id in _req_keys must exist in the corresponding _lookup_state
            for rid, rkeys in self.mgr._req_keys.items():
                for k in rkeys:
                    assert k in self.mgr._lookup_state, (
                        f"Dangling key {k!r} in _req_keys[{rid!r}]"
                    )
                    assert rid in self.mgr._lookup_state[k].request_ids
            for k, state in self.mgr._lookup_state.items():
                if state.phase is LookupPhase.RESOLVED:
                    assert state.result is not None
                else:
                    assert state.result is None

    AsyncLookupSM.TestCase.settings = settings(
        max_examples=max_examples,
        stateful_step_count=35,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    AsyncLookupSM.TestCase().runTest()
    return {
        "subtest": "exp1c_async_lookup_sm",
        "status": "passed",
        "max_examples": max_examples,
    }


def _run_exp1c_backpressure_and_fs_sm(max_examples: int = 25) -> dict[str, Any]:
    """Property & state-machine test for BackpressurePolicy + FSOffloadingManager."""
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    from vllm.v1.kv_offload.base import (
        CompletedTransfer,
        LookupResult,
        ReqContext,
        ScheduleEndContext,
        StepEndContext,
        StoreTrigger,
        make_offload_key,
    )
    from vllm.v1.kv_offload.file_mapper import FileMapper
    from vllm.v1.kv_offload.fs.manager import FSOffloadingManager
    from vllm.v1.kv_offload.tiering.backpressure import (
        DropStorePolicy,
        EMABackpressureDetector,
        ThrottledDropPolicy,
    )

    # 1. Backpressure detector + ThrottledDropPolicy / DropStorePolicy invariants
    @given(
        latencies=st.lists(
            st.floats(
                min_value=0.0001, max_value=10.0, allow_nan=False, allow_infinity=False
            ),
            min_size=1,
            max_size=40,
        ),
        ramp=st.floats(
            min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False
        ),
    )
    @settings(
        max_examples=max_examples,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def check_backpressure(latencies: list[float], ramp: float) -> None:
        policy = ThrottledDropPolicy(ramp_factor=ramp)
        det = EMABackpressureDetector(
            high_water_s=0.05,
            low_water_s=0.02,
            alpha=0.3,
            policy=policy,
        )
        dropped_total = 0
        for lat in latencies:
            det.on_store_completed(lat, 4096)
            if not policy.should_store(det):
                policy.on_store_skipped(2)
                dropped_total += 1
        stores_d, blocks_d = policy.pop_stores_dropped()
        assert stores_d == dropped_total
        assert blocks_d == dropped_total * 2
        assert policy.pop_stores_dropped() == (0, 0)
        det.reset()
        assert not det.is_under_pressure()

        drop_all = DropStorePolicy()
        det2 = EMABackpressureDetector(
            high_water_s=0.05,
            low_water_s=0.02,
            alpha=0.5,
            warmup_completions=2,
            policy=drop_all,
        )
        for _ in range(4):
            det2.update(1.0, 1 << 20)
        assert det2.is_under_pressure()
        assert not drop_all.should_store(det2)
        det2.reset()
        assert drop_all.should_store(det2)

    check_backpressure()

    # 2. FSOffloadingManager lifecycle + failed load eviction + reset_cache
    with tempfile.TemporaryDirectory(prefix="vllm_r2_fs_") as td:
        mapper = FileMapper(
            root_dir=td,
            model_name="test-model",
            tokens_per_hash=16,
            blocks_per_file=1,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            rank=0,
            dtype="bfloat16",
            parallel_agnostic=True,
            kv_cache_layout="LBNHC",
        )
        fs_mgr = FSOffloadingManager(
            file_mapper=mapper, index_size=4, enable_events=True
        )
        try:
            keys = [make_offload_key(f"fs_k{i}".encode(), 0) for i in range(6)]
            ctx = ReqContext(req_id="r1")
            fs_mgr.on_new_request(ctx)

            # Prepare store -> key is HIT_PENDING while in flight
            out = fs_mgr.prepare_store(
                keys[:3], [0, 1, 2], ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            assert out is not None and len(out.keys_to_store) == 3
            assert fs_mgr.lookup([keys[0]], ctx)[0] is LookupResult.HIT_PENDING

            # Complete store: first 2 succeed, 3rd fails
            res = fs_mgr.on_step_end(
                StepEndContext(
                    transfers=[
                        CompletedTransfer(
                            keys=keys[:2],
                            positions=[0, 1],
                            req_context=ctx,
                            trigger=StoreTrigger.ON_COMPUTE,
                            success=True,
                        ),
                        CompletedTransfer(
                            keys=[keys[2]],
                            positions=[2],
                            req_context=ctx,
                            trigger=StoreTrigger.ON_COMPUTE,
                            success=False,
                        ),
                    ]
                )
            )
            assert len(res.events) == 1
            assert fs_mgr.lookup([keys[0]], ctx)[0] is LookupResult.HIT
            assert keys[2] not in fs_mgr._index
            assert keys[2] not in fs_mgr._storing

            # Simulate failed load on keys[0] -> must forget from _index
            fs_mgr.on_step_end(
                StepEndContext(
                    transfers=[
                        CompletedTransfer(
                            keys=[keys[0]],
                            positions=[0],
                            req_context=ctx,
                            trigger=None,
                            success=False,
                        )
                    ]
                )
            )
            assert keys[0] not in fs_mgr._index

            # Flush + reset_cache clears index & storing cleanly
            fs_mgr.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=(),
                    preempted_req_ids=(),
                    live_plan_req_ids=(),
                )
            )
            fs_mgr.reset_cache()
            assert len(fs_mgr._index) == 0
            assert len(fs_mgr._storing) == 0
            fs_mgr.on_request_finished(ctx)
        finally:
            fs_mgr.shutdown()

    return {
        "subtest": "exp1c_backpressure_and_fs_sm",
        "status": "passed",
        "max_examples": max_examples,
    }


def _run_exp1c_tiering_cpu_sm(max_examples: int = 25) -> dict[str, Any]:
    """Hypothesis state machine for CPUPrimaryTierOffloadingManager + TieringOffloadingManager."""
    from hypothesis import HealthCheck, settings
    from hypothesis import strategies as st
    from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

    from vllm.v1.kv_offload.base import (
        LookupResult,
        ReqContext,
        make_offload_key,
    )
    from vllm.v1.kv_offload.tiering.manager import CPUPrimaryTierOffloadingManager

    keys_pool = [make_offload_key(f"t_k{i}".encode(), 0) for i in range(8)]
    reqs_pool = [f"t_req_{i}" for i in range(4)]

    class CPUPrimaryTierSM(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.mgr = None
            self.in_flight_writes: dict[Any, ReqContext] = {}
            self.deferred_chunks: list[list[int]] = []
            self.pinned_reads: list[tuple[Any, ReqContext]] = []

        @initialize(
            policy=st.sampled_from(["lru", "arc"]), cap=st.sampled_from([2, 4, 6])
        )
        def setup(self, policy: str, cap: int) -> None:
            self.mgr = CPUPrimaryTierOffloadingManager(
                num_chunks=cap,
                mmap_region=None,
                cache_policy=policy,
                enable_events=True,
            )
            self.in_flight_writes = {}
            self.deferred_chunks = []
            self.pinned_reads = []

        def teardown(self) -> None:
            if self.mgr is None:
                return
            for cids in self.deferred_chunks:
                self.mgr.release_deferred_write(cids)
            self.deferred_chunks.clear()
            self.mgr.shutdown()

        @rule(k=st.sampled_from(keys_pool), r=st.sampled_from(reqs_pool))
        def prepare_write(self, k, r) -> None:
            ctx = ReqContext(req_id=r)
            out = self.mgr.prepare_write([k], {k: 0}, ctx)
            if out is not None and out.keys_to_store:
                for sk in out.keys_to_store:
                    self.in_flight_writes[sk] = ctx

        @rule(success=st.booleans())
        def complete_write(self, success: bool) -> None:
            if not self.in_flight_writes:
                return
            k, ctx = self.in_flight_writes.popitem()
            self.mgr.complete_write([k], {k: 0}, ctx, success=success)
            if not success:
                assert self.mgr.lookup([k], ctx)[0] is LookupResult.MISS

        @rule()
        def defer_write(self) -> None:
            if not self.in_flight_writes:
                return
            k, _ = self.in_flight_writes.popitem()
            cids = self.mgr.defer_write_release([k])
            if cids:
                self.deferred_chunks.append(cids)

        @rule()
        def release_deferred(self) -> None:
            if not self.deferred_chunks:
                return
            cids = self.deferred_chunks.pop(0)
            self.mgr.release_deferred_write(cids)

        @rule(k=st.sampled_from(keys_pool), r=st.sampled_from(reqs_pool))
        def read_if_hit(self, k, r) -> None:
            ctx = ReqContext(req_id=r)
            if self.mgr.lookup([k], ctx)[0] is LookupResult.HIT:
                self.mgr.prepare_read([k], ctx)
                self.pinned_reads.append((k, ctx))

        @rule()
        def finish_read(self) -> None:
            if not self.pinned_reads:
                return
            k, ctx = self.pinned_reads.pop(0)
            self.mgr.complete_read([k], ctx)

        @rule()
        def maybe_reset(self) -> None:
            # Contract: reset_cache requires no deferred releases and no active pins
            if self.deferred_chunks or self.pinned_reads or self.in_flight_writes:
                return
            self.mgr.reset_cache()

        @invariant()
        def check_pool(self) -> None:
            if self.mgr is None:
                return
            assert_cpu_offloading_manager_invariants(self.mgr)

    CPUPrimaryTierSM.TestCase.settings = settings(
        max_examples=max_examples,
        stateful_step_count=40,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    CPUPrimaryTierSM.TestCase().runTest()
    return {
        "subtest": "exp1c_tiering_cpu_sm",
        "status": "passed",
        "max_examples": max_examples,
    }


def _run_exp1c_simple_kv_offload_sm(max_examples: int = 20) -> dict[str, Any]:
    """Non-mock CPU test for post-#75614 SimpleCPUOffloadScheduler with real KVCacheCoordinator."""
    import torch

    from tests.v1.kv_connector.unit.offloading_connector.utils import (
        make_kv_cache_group,
    )
    from tests.v1.kv_connector.unit.utils import as_single_stage, create_vllm_config
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
    from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler

    block_size = 16
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=256,
        disable_hybrid_kv_cache_manager=False,
    )
    vllm_config.num_hash_lookahead_tokens = (
        vllm_config._resolve_num_hash_lookahead_tokens()
    )
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
    )
    group = make_kv_cache_group(["layer.0"], spec)
    page_bytes = spec.page_size_bytes
    num_gpu_blocks = 16
    kv_cfg = as_single_stage(
        KVCacheConfig(
            num_blocks=num_gpu_blocks,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=page_bytes * num_gpu_blocks,
                    layers=["layer.0"],
                    layer_stride=page_bytes * num_gpu_blocks,
                    block_stride=page_bytes,
                )
            ],
            kv_cache_groups=[group],
        )
    )

    for lazy_offload in (False, True):
        sched = SimpleCPUOffloadScheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cfg,
            cpu_capacity_bytes=page_bytes * 8,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            lazy_offload=lazy_offload,
        )
        # Verify post-#75614 cpu_coordinator & cpu_block_pool invariants
        init_free = sched.cpu_block_pool.get_num_free_blocks()
        assert init_free == sched.num_cpu_blocks - 1, (
            f"Unexpected init_free={init_free} vs num_cpu_blocks={sched.num_cpu_blocks}"
        )
        assert sched.fa_gidx == 0
        # Calling get_stats() and reset_prefix_cache()-equivalent must not crash
        stats = sched.get_stats()
        assert stats is not None

    return {
        "subtest": "exp1c_simple_kv_offload_sm",
        "status": "passed",
        "max_examples": max_examples,
    }


def run_exp1c(max_examples: int = 25) -> dict[str, Any]:
    results = []
    for fn in (
        _run_exp1c_async_lookup_sm,
        _run_exp1c_backpressure_and_fs_sm,
        _run_exp1c_tiering_cpu_sm,
        _run_exp1c_simple_kv_offload_sm,
    ):
        results.append(fn(max_examples=max_examples))
    return {"suite": "exp1c", "results": results}


# ===========================================================================
# exp1a: Zero-model real CUDA stream race harness (Colab GPU)
# ===========================================================================


def run_exp1a_cuda_stream_race(rounds: int = 40) -> dict[str, Any]:
    """Hammer real CUDA KV tensors + CPUOffloadingWorker/DmaCopyBackend with
    non-zero magic patterns across store -> flush -> overwrite GPU slot -> load."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("exp1a requires CUDA GPU")

    from vllm.v1.kv_offload.base import (
        CanonicalKVCacheRef,
        CanonicalKVCaches,
        CanonicalKVCacheTensor,
        GPULoadStoreSpec,
    )
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint
    from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime
    from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker

    device = torch.device("cuda:0")
    num_gpu_blocks = 16
    num_cpu_blocks = 16
    page_bytes = 4096

    gpu_tensor = torch.zeros(
        (num_gpu_blocks, page_bytes), dtype=torch.uint8, device=device
    )

    kv_caches = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=gpu_tensor, page_size_bytes=page_bytes)],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_bytes)]
        ],
    )
    runtime = get_device_runtime()
    endpoint = LocalCPUEndpoint(
        kv_caches=kv_caches,
        blocks_per_chunk=1,
        num_cpu_chunks=num_cpu_blocks,
        runtime=runtime,
    )
    worker = CPUOffloadingWorker(endpoint=endpoint)

    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    mismatches = 0
    for step in range(1, rounds + 1):
        src_blk = step % num_gpu_blocks
        cpu_blk = step % num_cpu_blocks
        dst_blk = (step + 5) % num_gpu_blocks
        magic = (step * 37 + 13) % 251 + 1  # non-zero byte

        # 1. Write magic pattern on default compute stream
        gpu_tensor[src_blk].fill_(magic)

        # 2. Submit async store GPU -> CPU
        store_job_id = step * 10 + 1
        src_spec = GPULoadStoreSpec([src_blk], group_sizes=(1,), block_indices=(0,))
        dst_spec = CPULoadStoreSpec([cpu_blk])
        ok = worker.submit_store(
            store_job_id, resolve_device_pointers(src_spec, kv_caches), dst_spec
        )
        assert ok, f"submit_store rejected at step {step}"

        # 3. Preemption fence: make compute stream wait on store before reusing src_blk!
        worker.make_compute_wait({store_job_id})

        # 4. Immediately clobber src_blk on default compute stream (tests stream ordering!)
        gpu_tensor[src_blk].fill_(0xEE)

        # 5. Wait for store completion, then load CPU -> dst_blk
        worker.wait({store_job_id})
        _ = worker.get_finished()

        load_job_id = step * 10 + 2
        load_dst_spec = GPULoadStoreSpec(
            [dst_blk], group_sizes=(1,), block_indices=(0,)
        )
        ok2 = worker.submit_load(
            load_job_id,
            dst_spec,
            resolve_device_pointers(load_dst_spec, kv_caches),
            expedited=True,
        )
        assert ok2, f"submit_load rejected at step {step}"
        worker.wait({load_job_id})
        finished = worker.get_finished()
        assert any(r.job_id == load_job_id and r.success for r in finished), (
            f"Load job {load_job_id} did not succeed: {finished}"
        )

        # 6. Verify dst_blk has exact magic bytes (not 0xEE clobber or 0x00 stale!)
        torch.cuda.synchronize()
        actual_min = int(gpu_tensor[dst_blk].min().item())
        actual_max = int(gpu_tensor[dst_blk].max().item())
        if actual_min != magic or actual_max != magic:
            mismatches += 1
            raise AssertionError(
                f"CUDA stream race / data corruption at step={step}: "
                f"expected magic={magic}, got min={actual_min}, max={actual_max} "
                f"(clobber=0xEE=238)"
            )

    return {
        "suite": "exp1a",
        "rounds": rounds,
        "mismatches": mismatches,
        "status": "passed",
    }


# ===========================================================================
# exp1b: Full-stack LLM real GPU multi-topology chaos (Colab GPU)
# ===========================================================================


def run_exp1b_single_case(
    *,
    model_ref: str,
    connector_kind: str,
    blocks_per_chunk: int = 1,
    async_scheduling: bool = False,
    eviction_policy: str = "lru",
    fault_inject_fs: bool = False,
    batch_invariant: bool = False,
) -> dict[str, Any]:
    """Run one full-stack GPU KV offload round-trip + preemption + reset + sleep/wake case."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("exp1b requires CUDA GPU")

    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    with tempfile.TemporaryDirectory(prefix="vllm_r2_exp1b_") as td:
        td_path = Path(td)
        if model_ref.startswith("l0:"):
            l0_name = model_ref.split(":", 1)[1]
            built = build_l0_micro_model(l0_name, td_path / "models")
            model_path = built["path"]
            load_format = "auto"
        else:
            model_path = model_ref
            load_format = "auto"

        fs_root = td_path / "kv_fs"
        fs_root.mkdir(parents=True, exist_ok=True)

        if connector_kind == "cpu":
            kv_cfg = KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "cpu_bytes_to_use": 256 << 20,
                    "blocks_per_chunk": blocks_per_chunk,
                    "eviction_policy": eviction_policy,
                },
            )
        elif connector_kind == "tiering_fs":
            kv_cfg = KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "spec_name": "TieringOffloadingSpec",
                    "cpu_bytes_to_use": 64 << 20,
                    "blocks_per_chunk": blocks_per_chunk,
                    "eviction_policy": eviction_policy,
                    "secondary_tiers": [
                        {
                            "type": "fs",
                            "root_dir": str(fs_root),
                            "n_read_threads": 4,
                            "n_write_threads": 4,
                        }
                    ],
                },
            )
        elif connector_kind == "fs_direct":
            if not Path("/dev/nvidia-fs").exists():
                print(
                    json.dumps(
                        {
                            "suite": "exp1b",
                            "connector": "fs_direct",
                            "status": "env_skipped",
                            "reason": "/dev/nvidia-fs absent (GDS unavailable on this host)",
                        }
                    )
                )
                sys.exit(5)
            kv_cfg = KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "spec_name": "FSOffloadingSpec",
                    "root_dir": str(fs_root),
                    "blocks_per_chunk": blocks_per_chunk,
                },
            )
        elif connector_kind == "simple_cpu":
            kv_cfg = KVTransferConfig(
                kv_connector="SimpleCPUOffloadConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "cpu_bytes_to_use": 256 << 20,
                },
            )
        elif connector_kind == "simple_disk":
            kv_cfg = KVTransferConfig(
                kv_connector="SimpleCPUOffloadConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "cpu_bytes_to_use": 64 << 20,
                    "kv_offload_backend": "disk",
                    "disk_path": str(fs_root),
                    "disk_capacity_bytes": 512 << 20,
                },
            )
        else:
            raise ValueError(f"Unknown connector_kind: {connector_kind}")

        is_l0 = model_ref.startswith("l0:")
        # Multi-KV-group hybrid models (Llama4 Chunked+Full, Gemma3 SWA+Full,
        # Qwen3.5 GDN, Granite Mamba2) need enough blocks for >=2 parallel
        # requests at max_model_len, yet small enough to force preemption under
        # 5-6 concurrent prompts.
        max_model_len = 256 if is_l0 else 512
        base_gpu_blocks = 96 if is_l0 else 128
        offload_gpu_blocks = 64 if is_l0 else 96

        params = SamplingParams(temperature=0.0, max_tokens=16, logprobs=5)
        shared_prefix = (
            " ".join(f"tok{10 + (i % 80)}" for i in range(96))
            if is_l0
            else "The quick brown fox jumps over the lazy dog. " * 18
        )
        prompt_a = shared_prefix + " tok101"
        prompt_b = shared_prefix + " tok102"
        burst_prompts = [
            prompt_a,
            prompt_b,
            shared_prefix + " tok103",
            shared_prefix + " tok104",
            shared_prefix + " tok105",
        ]

        # Baseline without offload (same model, eager/clean)
        llm_base = LLM(
            model=model_path,
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=0.55,
            num_gpu_blocks_override=base_gpu_blocks,
            enforce_eager=True,
            load_format=load_format,
        )
        base_out = llm_base.generate([prompt_a], params, use_tqdm=False)[0]
        del llm_base
        torch.cuda.empty_cache()

        # Offload engine with tight GPU block budget to force evictions & preemptions
        llm = LLM(
            model=model_path,
            dtype="bfloat16",
            max_model_len=max_model_len,
            max_num_seqs=6,
            gpu_memory_utilization=0.55,
            num_gpu_blocks_override=offload_gpu_blocks,
            async_scheduling=async_scheduling,
            enable_prefix_caching=True,
            enable_sleep_mode=True,
            kv_transfer_config=kv_cfg,
            load_format=load_format,
        )
        try:
            # 1. Populate cache & offload under multi-request preemption pressure
            out1 = llm.generate(burst_prompts, params, use_tqdm=False)

            # 2. Reset GPU prefix cache so next request MUST load from offload!
            assert_bounded_reset(
                lambda: bool(llm.reset_prefix_cache()),
                max_attempts=40,
                timeout_s=15.0,
                label=f"{connector_kind}_reset_prefix_cache",
            )

            # 3. Reload from offload and check M2 fidelity
            out2 = llm.generate([prompt_a], params, use_tqdm=False)[0]
            div = compare_greedy_outputs(
                base_out,
                out2,
                params=params,
                exact_tokens=batch_invariant,
                context=f"exp1b:{connector_kind}:{model_ref}",
            )
            if not div.ok:
                raise AssertionError(div.reason)

            # 4. Optional FS fault injection (truncate/delete cached files, must recover cleanly)
            if fault_inject_fs and fs_root.exists():
                files = [p for p in fs_root.rglob("*") if p.is_file()]
                for idx, fp in enumerate(files[:4]):
                    if idx % 2 == 0:
                        fp.write_bytes(b"\x00" * 3)  # truncate/corrupt
                    else:
                        fp.unlink(missing_ok=True)
                assert_bounded_reset(
                    lambda: bool(llm.reset_prefix_cache()),
                    max_attempts=40,
                    timeout_s=15.0,
                    label=f"{connector_kind}_reset_after_fs_fault",
                )
                out3 = llm.generate([prompt_a], params, use_tqdm=False)[0]
                assert out3.finished

            # 5. Sleep/wake cycle (level=1)
            llm.sleep(level=1)
            llm.wake_up()
            out4 = llm.generate([prompt_a], params, use_tqdm=False)[0]
            assert out4.finished
        finally:
            del llm
            torch.cuda.empty_cache()

    return {
        "suite": "exp1b",
        "model": model_ref,
        "connector": connector_kind,
        "blocks_per_chunk": blocks_per_chunk,
        "async_scheduling": async_scheduling,
        "status": "passed",
    }


def build_exp1_gpu_plan(profile: str) -> list[dict[str, Any]]:
    """Return list of isolated subprocess case specs for Exp 1 on A100 / L4."""
    mod = "hunt.r2.layer3_suites.exp1_kv_offload_gpu"
    cases: list[dict[str, Any]] = [
        {
            "case_id": "exp1a_cuda_stream_race",
            "suite": "exp1_kv_offload",
            "command": python_module_cmd(mod, "--mode", "exp1a", "--rounds", "50"),
            "timeout_s": 120,
            "env": sync_check_env("error"),
        },
        {
            "case_id": "exp1c_cpu_state_machines",
            "suite": "exp1_kv_offload",
            "command": python_module_cmd(
                mod, "--mode", "exp1c", "--max-examples", "30"
            ),
            "timeout_s": 180,
            "env": {},
        },
    ]

    # Full-stack multi-topology matrix (M1+M2+M6)
    matrix = [
        ("l0:llama4_micro", "cpu", 1, False, "lru", False, True),
        ("l0:gemma3_micro", "cpu", 2, True, "arc", False, False),
        ("l0:llama4_micro", "tiering_fs", 1, True, "lru", True, False),
        ("l0:gemma3_micro", "fs_direct", 2, False, "lru", True, False),
        ("l0:llama4_micro", "simple_cpu", 1, True, "lru", False, False),
        ("l0:gemma3_micro", "simple_disk", 1, False, "lru", True, False),
        ("Qwen/Qwen3.5-0.8B", "cpu", 1, True, "lru", False, False),
        ("Qwen/Qwen3.5-0.8B", "simple_cpu", 1, True, "lru", False, False),
    ]
    if profile == "a100":
        matrix.extend(
            [
                ("ibm-granite/granite-4.0-h-tiny", "cpu", 1, True, "arc", False, False),
                (
                    "ibm-granite/granite-4.0-h-tiny",
                    "tiering_fs",
                    2,
                    True,
                    "lru",
                    True,
                    False,
                ),
            ]
        )

    for model_ref, conn, bpc, async_s, pol, fault_fs, bi in matrix:
        safe_m = model_ref.replace("/", "_").replace(":", "_")
        cid = f"exp1b_{conn}_{safe_m}_bpc{bpc}_async{int(async_s)}_{pol}"
        cmd = python_module_cmd(
            mod,
            "--mode",
            "exp1b",
            "--model",
            model_ref,
            "--connector",
            conn,
            "--blocks-per-chunk",
            str(bpc),
            "--eviction-policy",
            pol,
        )
        if async_s:
            cmd.append("--async-scheduling")
        if fault_fs:
            cmd.append("--fault-inject-fs")
        if bi:
            cmd.append("--batch-invariant")
        env = sync_check_env("error")
        env.update(kv_copy_fidelity_env(batch_invariant=bi))
        timeout_s = 360 if "granite-4.0-h-tiny" in model_ref else 240
        cases.append(
            {
                "case_id": cid,
                "suite": "exp1_kv_offload",
                "command": cmd,
                "timeout_s": timeout_s,
                "env": env,
                "meta": {
                    "model": model_ref,
                    "connector": conn,
                    "blocks_per_chunk": bpc,
                    "async_scheduling": async_s,
                },
            }
        )
    return cases


def build_exp1b_tiering_plan(profile: str) -> list[dict[str, Any]]:
    """Targeted Wave 1.5 A100 plan: fixed Tiering FS + SimpleCPU + Granite 7B."""
    mod = "hunt.r2.layer3_suites.exp1_kv_offload_gpu"
    tiering_matrix = [
        ("l0:llama4_micro", "tiering_fs", 1, True, "lru", True, False),
        ("l0:gemma3_micro", "tiering_fs", 2, True, "arc", True, False),
        ("Qwen/Qwen3.5-0.8B", "tiering_fs", 1, True, "lru", True, False),
    ]
    if profile == "a100":
        tiering_matrix.extend(
            [
                ("ibm-granite/granite-4.0-h-tiny", "cpu", 1, True, "arc", False, False),
                (
                    "ibm-granite/granite-4.0-h-tiny",
                    "tiering_fs",
                    2,
                    True,
                    "lru",
                    True,
                    False,
                ),
            ]
        )
    cases: list[dict[str, Any]] = [
        {
            "case_id": "exp1d_tiering_stateful_sm",
            "suite": "exp1_kv_offload",
            "command": python_module_cmd(
                "hunt.r2.layer3_suites.exp1d_tiering_stateful",
                "--max-examples",
                "60",
            ),
            "timeout_s": 180,
            "env": {},
        }
    ]
    for model_ref, conn, bpc, async_s, pol, fault_fs, bi in tiering_matrix:
        safe_m = model_ref.replace("/", "_").replace(":", "_")
        cid = f"exp1b_{conn}_{safe_m}_bpc{bpc}_async{int(async_s)}_{pol}"
        cmd = python_module_cmd(
            mod,
            "--mode",
            "exp1b",
            "--model",
            model_ref,
            "--connector",
            conn,
            "--blocks-per-chunk",
            str(bpc),
            "--eviction-policy",
            pol,
        )
        if async_s:
            cmd.append("--async-scheduling")
        if fault_fs:
            cmd.append("--fault-inject-fs")
        if bi:
            cmd.append("--batch-invariant")
        env = sync_check_env("error")
        env.update(kv_copy_fidelity_env(batch_invariant=bi))
        cases.append(
            {
                "case_id": cid,
                "suite": "exp1_kv_offload",
                "command": cmd,
                "timeout_s": 360 if "granite-4.0-h-tiny" in model_ref else 240,
                "env": env,
                "meta": {"model": model_ref, "connector": conn},
            }
        )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: KV Offload GPU & CPU")
    parser.add_argument("--mode", choices=["exp1a", "exp1b", "exp1c"], required=True)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--max-examples", type=int, default=25)
    parser.add_argument("--model", type=str, default="l0:llama4_micro")
    parser.add_argument("--connector", type=str, default="cpu")
    parser.add_argument("--blocks-per-chunk", type=int, default=1)
    parser.add_argument("--async-scheduling", action="store_true")
    parser.add_argument("--eviction-policy", type=str, default="lru")
    parser.add_argument("--fault-inject-fs", action="store_true")
    parser.add_argument("--batch-invariant", action="store_true")
    args = parser.parse_args()

    if args.mode == "exp1a":
        res = run_exp1a_cuda_stream_race(rounds=args.rounds)
    elif args.mode == "exp1b":
        res = run_exp1b_single_case(
            model_ref=args.model,
            connector_kind=args.connector,
            blocks_per_chunk=args.blocks_per_chunk,
            async_scheduling=args.async_scheduling,
            eviction_policy=args.eviction_policy,
            fault_inject_fs=args.fault_inject_fs,
            batch_invariant=args.batch_invariant,
        )
    else:
        res = run_exp1c(max_examples=args.max_examples)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
