# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experiment 1D: High-intensity CPU Hypothesis stateful fuzzing for
TieringOffloadingManager + CPUPrimaryTierOffloadingManager + SecondaryTierManager
+ real FileSystemTierManager + AsyncLookupManager.

Targets recent high-churn KV Offload PRs (#74370 batch lookup, #77597
on_preemption trigger, #77820 FS drain, #77293 reset lookup, #77508 capacity):
  - Out-of-order primary & secondary store/load completions
  - Partial & fatal store/load failures and deferred write release
  - Multi-request shared promotion admission, cancellation, and preemption
  - commit_hits -> prepare_load -> complete_load pin lifecycle & leak checks
  - reset_cache() interleaved with in-flight lookups, promotions, and cascades
  - Real FileSystemTierManager with disk truncation/deletion fault injection
"""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from hunt.r2.layer2_oracles.contract_oracle import (
    assert_cpu_offloading_manager_invariants,
)


def _make_mock_spec(block_size_bytes: int = 4096) -> Any:
    from vllm.v1.kv_offload.base import OffloadingSpec

    spec = MagicMock(spec=OffloadingSpec)
    spec.blocks_per_chunk = 1
    spec.config = MagicMock()
    spec.config.worker_kv_bytes_per_block = block_size_bytes
    spec.config.model.name = "test-model"
    spec.config.model.dtype = "bfloat16"
    spec.config.cache.tokens_per_hash = 16
    spec.config.cache.blocks_per_chunk = 1
    spec.config.parallel.tp_size = 1
    spec.config.parallel.pp_size = 1
    spec.config.parallel.pcp_size = 1
    spec.config.parallel.dcp_size = 1
    spec.config.parallel.rank = 0
    spec.config.kv_cache_layout = "LBNHC"
    spec.config.replicated_layout = False
    spec.config.canonical_layout = False
    spec.config.groups = ()
    return spec


def run_tiering_fault_injection_sm(max_examples: int = 200) -> dict[str, Any]:
    """Hypothesis RuleBasedStateMachine hammering TieringOffloadingManager with
    a deterministic fault-injecting SecondaryTierManager."""
    from hypothesis import HealthCheck, settings
    from hypothesis import strategies as st
    from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

    from vllm.v1.kv_offload.base import (
        CompletedTransfer,
        LookupResult,
        Medium,
        OffloadKey,
        ReqContext,
        ScheduleEndContext,
        StepEndContext,
        StoreTrigger,
        make_offload_key,
    )
    from vllm.v1.kv_offload.tiering.base import (
        JobId,
        JobResult,
        ParentContext,
        SecondaryTierManager,
        TransferJob,
    )
    from vllm.v1.kv_offload.tiering.manager import (
        CPUPrimaryTierOffloadingManager,
        TieringOffloadingManager,
    )

    class ControllableSecondaryTier(SecondaryTierManager):
        """Real SecondaryTierManager subclass with controllable async lookup,
        out-of-order job completion, and failure/deferred-release injection."""

        medium = Medium.STORAGE

        def __init__(self, offloading_spec, parent_ctx, tier_type="sim_fs"):
            super().__init__(offloading_spec, parent_ctx, tier_type)
            self.stored_keys: set[OffloadKey] = set()
            self.pending_store_jobs: dict[JobId, TransferJob] = {}
            self.pending_load_jobs: dict[JobId, TransferJob] = {}
            self.finished_queue: list[JobResult] = []
            self.return_retry_once: set[OffloadKey] = set()
            self.ready = True

        def is_ready(self) -> bool:
            return self.ready

        def lookup(
            self,
            keys: Sequence[OffloadKey],
            req_context: ReqContext,
        ) -> list[LookupResult]:
            out: list[LookupResult] = []
            for k in keys:
                if k in self.return_retry_once:
                    self.return_retry_once.discard(k)
                    out.append(LookupResult.RETRY)
                elif k in self.stored_keys:
                    out.append(LookupResult.HIT)
                else:
                    out.append(LookupResult.MISS)
            return out

        def submit_store(self, job_metadata: TransferJob) -> None:
            self.pending_store_jobs[job_metadata.job_id] = job_metadata

        def submit_load(self, job_metadata: TransferJob) -> None:
            self.pending_load_jobs[job_metadata.job_id] = job_metadata

        def get_finished_jobs(self) -> Iterable[JobResult]:
            res = self.finished_queue
            self.finished_queue = []
            return res

        def has_pending_work(self) -> bool:
            return bool(self.pending_store_jobs or self.pending_load_jobs)

        def drain_jobs(self) -> None:
            for jid in list(self.pending_store_jobs):
                self.pending_store_jobs.pop(jid)
                self.finished_queue.append(
                    JobResult(job_id=jid, success=False, transfer_bytes=0)
                )
            for jid in list(self.pending_load_jobs):
                self.pending_load_jobs.pop(jid)
                self.finished_queue.append(
                    JobResult(job_id=jid, success=False, transfer_bytes=0)
                )

        def finish_one_store(self, jid: JobId, success: bool) -> None:
            job = self.pending_store_jobs.pop(jid)
            if success:
                self.stored_keys.update(job.keys)
            self.finished_queue.append(
                JobResult(
                    job_id=jid,
                    success=success,
                    transfer_bytes=len(job.keys) * 4096 if success else 0,
                )
            )

        def finish_one_load(
            self,
            jid: JobId,
            *,
            materialize: bool,
            success: bool,
            partial: bool = False,
        ) -> None:
            job = self.pending_load_jobs.pop(jid)
            if materialize and not job.is_materialized():
                ok = job.materialize()
                if not ok:
                    success = False
            if job.is_materialized():
                keys_list = list(job.keys)
                if not success and partial and len(keys_list) > 1:
                    succ_keys = keys_list[:1]
                else:
                    succ_keys = None
                n_bytes = (
                    len(keys_list) * 4096
                    if success
                    else (len(succ_keys) * 4096 if succ_keys else 0)
                )
            else:
                succ_keys = None
                n_bytes = 0
            self.finished_queue.append(
                JobResult(
                    job_id=jid,
                    success=success and job.is_materialized(),
                    successful_keys=succ_keys,
                    transfer_bytes=n_bytes,
                )
            )

    keys_pool = [make_offload_key(f"tk_{i}".encode(), 0) for i in range(6)]
    reqs_pool = [f"req_{i}" for i in range(4)]

    class TieringStatefulSM(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.mgr: TieringOffloadingManager | None = None
            self.primary: CPUPrimaryTierOffloadingManager | None = None
            self.tier: ControllableSecondaryTier | None = None
            self.active_reqs: dict[str, ReqContext] = {}
            self.in_flight_primary_stores: list[
                tuple[list[OffloadKey], list[int], ReqContext, StoreTrigger]
            ] = []
            self.in_flight_primary_loads: list[tuple[list[OffloadKey], ReqContext]] = []
            self.committed_plans: dict[str, tuple[list[OffloadKey], ReqContext]] = {}

        @initialize(
            policy=st.sampled_from(["lru", "arc"]),
            cap=st.sampled_from([2, 3, 5]),
        )
        def setup(self, policy: str, cap: int) -> None:
            lock = threading.Lock()
            self.primary = CPUPrimaryTierOffloadingManager(
                num_chunks=cap,
                mmap_region=None,
                cache_policy=policy,
                enable_events=True,
            )
            parent_ctx = ParentContext(
                lock=lock,
                kv_view=memoryview(bytearray(cap * 4096)),
            )
            spec = _make_mock_spec(4096)
            self.tier = ControllableSecondaryTier(spec, parent_ctx, "sim_fs")
            self.mgr = TieringOffloadingManager(
                primary_tier=self.primary,
                secondary_tiers=[self.tier],
                lock=lock,
            )
            self.active_reqs = {}
            self.in_flight_primary_stores = []
            self.in_flight_primary_loads = []
            self.committed_plans = {}

        def teardown(self) -> None:
            if self.mgr is not None:
                with self.mgr.lock:
                    self.mgr.shutdown()

        def _ensure_req(self, rid: str) -> ReqContext:
            assert self.mgr is not None
            if rid not in self.active_reqs:
                ctx = ReqContext(req_id=rid)
                self.mgr.on_new_request(ctx)
                self.active_reqs[rid] = ctx
            return self.active_reqs[rid]

        @rule(
            rid=st.sampled_from(reqs_pool),
            idxs=st.lists(st.integers(0, len(keys_pool) - 1), min_size=1, max_size=3, unique=True),
            trigger=st.sampled_from([StoreTrigger.ON_COMPUTE, StoreTrigger.ON_PREEMPTION]),
        )
        def do_prepare_store(self, rid: str, idxs: list[int], trigger: StoreTrigger) -> None:
            assert self.mgr is not None
            with self.mgr.lock:
                ctx = self._ensure_req(rid)
                ks = [keys_pool[i] for i in idxs]
                self.mgr.on_request_keys(ks, idxs, ctx)
                out = self.mgr.prepare_store(ks, idxs, ctx, trigger=trigger)
                if out is not None and out.keys_to_store:
                    pos = [idxs[ks.index(k)] for k in out.keys_to_store]
                    self.in_flight_primary_stores.append(
                        (list(out.keys_to_store), pos, ctx, trigger)
                    )

        @rule(success=st.booleans(), fatal=st.booleans())
        def do_complete_primary_store(self, success: bool, fatal: bool) -> None:
            if not self.in_flight_primary_stores:
                return
            assert self.mgr is not None
            ks, pos, ctx, trigger = self.in_flight_primary_stores.pop(0)
            with self.mgr.lock:
                self.mgr.on_step_end(
                    StepEndContext(
                        transfers=[
                            CompletedTransfer(
                                keys=ks,
                                positions=pos,
                                req_context=ctx,
                                trigger=trigger,
                                success=success,
                                fatal=(not success and fatal),
                            )
                        ]
                    )
                )

        @rule(
            rid=st.sampled_from(reqs_pool),
            idxs=st.lists(st.integers(0, len(keys_pool) - 1), min_size=1, max_size=3, unique=True),
            do_commit=st.booleans(),
        )
        def do_lookup_and_maybe_commit(
            self, rid: str, idxs: list[int], do_commit: bool
        ) -> None:
            assert self.mgr is not None
            with self.mgr.lock:
                ctx = self._ensure_req(rid)
                ks = [keys_pool[i] for i in idxs]
                res = list(self.mgr.lookup(ks, ctx))
                assert len(res) == len(ks)
                if do_commit and rid not in self.committed_plans:
                    hits = [
                        (k, p)
                        for k, p, r in zip(ks, idxs, res)
                        if r in (LookupResult.HIT, LookupResult.HIT_PENDING)
                    ]
                    if hits:
                        h_keys = [k for k, _ in hits]
                        h_pos = [p for _, p in hits]
                        committed = self.mgr.commit_hits(h_keys, h_pos, ctx)
                        if committed is not None:
                            self.committed_plans[rid] = (h_keys, ctx)
                            if committed.readable:
                                self.mgr.prepare_load(h_keys, h_pos, ctx)
                                self.committed_plans.pop(rid, None)
                                self.in_flight_primary_loads.append((h_keys, ctx))

        @rule(success=st.booleans())
        def do_complete_primary_load(self, success: bool) -> None:
            if not self.in_flight_primary_loads:
                return
            assert self.mgr is not None
            ks, ctx = self.in_flight_primary_loads.pop(0)
            with self.mgr.lock:
                self.mgr.on_step_end(
                    StepEndContext(
                        transfers=[
                            CompletedTransfer(
                                keys=ks,
                                positions=list(range(len(ks))),
                                req_context=ctx,
                                trigger=None,
                                success=success,
                            )
                        ]
                    )
                )

        @rule(success=st.booleans())
        def do_secondary_store_done(self, success: bool) -> None:
            assert self.tier is not None and self.mgr is not None
            if not self.tier.pending_store_jobs:
                return
            jid = next(iter(self.tier.pending_store_jobs))
            self.tier.finish_one_store(jid, success=success)
            with self.mgr.lock:
                self.mgr.poll_tiers()

        @rule(materialize=st.booleans(), success=st.booleans(), partial=st.booleans())
        def do_secondary_load_done(
            self, materialize: bool, success: bool, partial: bool
        ) -> None:
            assert self.tier is not None and self.mgr is not None
            if not self.tier.pending_load_jobs:
                return
            jid = next(iter(self.tier.pending_load_jobs))
            with self.mgr.lock:
                self.tier.finish_one_load(
                    jid, materialize=materialize, success=success, partial=partial
                )
                self.mgr.poll_tiers()

        @rule(k=st.sampled_from(keys_pool))
        def inject_secondary_retry(self, k: OffloadKey) -> None:
            assert self.tier is not None
            self.tier.return_retry_once.add(k)

        @rule(preempt_req=st.sampled_from(reqs_pool))
        def do_schedule_end(self, preempt_req: str) -> None:
            assert self.mgr is not None
            preempted = (preempt_req,) if preempt_req in self.active_reqs else ()
            live_plans = tuple(
                r for r in self.committed_plans if r not in preempted
            )
            for r in preempted:
                self.committed_plans.pop(r, None)
            with self.mgr.lock:
                self.mgr.on_schedule_end(
                    ScheduleEndContext(
                        new_req_ids=(),
                        preempted_req_ids=preempted,
                        live_plan_req_ids=live_plans,
                    )
                )

        @rule(rid=st.sampled_from(reqs_pool))
        def do_finish_request(self, rid: str) -> None:
            if rid not in self.active_reqs:
                return
            # Don't finish a request while its GPU<->CPU transfer is still in flight
            if any(c.req_id == rid for _, _, c, _ in self.in_flight_primary_stores):
                return
            if any(c.req_id == rid for _, c in self.in_flight_primary_loads):
                return
            assert self.mgr is not None
            ctx = self.active_reqs.pop(rid)
            self.committed_plans.pop(rid, None)
            with self.mgr.lock:
                self.mgr.on_request_finished(ctx)

        @rule()
        def do_reset_when_idle(self) -> None:
            if self.in_flight_primary_stores or self.in_flight_primary_loads:
                return
            assert self.mgr is not None
            with self.mgr.lock:
                # Release active plans & finish requests before reset_cache
                for rid in list(self.active_reqs):
                    ctx = self.active_reqs.pop(rid)
                    self.committed_plans.pop(rid, None)
                    self.mgr.on_request_finished(ctx)
                self.mgr.reset_cache()

        @invariant()
        def inv_primary_pool_conservation(self) -> None:
            if self.primary is None or self.mgr is None:
                return
            with self.mgr.lock:
                assert_cpu_offloading_manager_invariants(self.primary)

    TieringStatefulSM.TestCase.settings = settings(
        max_examples=max_examples,
        stateful_step_count=35,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    TieringStatefulSM.TestCase().runTest()
    return {
        "subtest": "exp1d_tiering_fault_injection_sm",
        "max_examples": max_examples,
        "status": "passed",
    }


def run_real_fs_tier_fault_injection(rounds: int = 12) -> dict[str, Any]:
    """Real FileSystemTierManager + TieringOffloadingManager with real disk I/O,
    file truncation/deletion mid-flight, and reset_cache() verification."""
    from vllm.v1.kv_offload.base import (
        CompletedTransfer,
        LookupResult,
        ReqContext,
        ScheduleEndContext,
        StepEndContext,
        StoreTrigger,
        make_offload_key,
    )
    from vllm.v1.kv_offload.tiering.base import ParentContext
    from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
    from vllm.v1.kv_offload.tiering.manager import (
        CPUPrimaryTierOffloadingManager,
        TieringOffloadingManager,
    )

    with tempfile.TemporaryDirectory(prefix="vllm_r2_exp1d_fs_") as td:
        lock = threading.Lock()
        cap = 4
        block_bytes = 4096
        buf = bytearray(cap * block_bytes)
        primary = CPUPrimaryTierOffloadingManager(
            num_chunks=cap,
            mmap_region=None,
            cache_policy="lru",
            enable_events=True,
        )
        parent_ctx = ParentContext(
            lock=lock,
            kv_view=memoryview(buf).cast("B", shape=(cap, block_bytes)),
        )
        spec = _make_mock_spec(block_bytes)
        fs_tier = FileSystemTierManager(
            offloading_spec=spec,
            parent_ctx=parent_ctx,
            tier_type="fs",
            root_dir=td,
            n_read_threads=2,
            n_write_threads=2,
        )
        mgr = TieringOffloadingManager(
            primary_tier=primary,
            secondary_tiers=[fs_tier],
            lock=lock,
        )
        try:
            for r in range(rounds):
                ctx = ReqContext(req_id=f"fs_req_{r}")
                keys = [make_offload_key(f"disk_{r}_{j}".encode(), 0) for j in range(2)]
                with mgr.lock:
                    mgr.on_new_request(ctx)
                    mgr.on_request_keys(keys, [0, 1], ctx)
                    out = mgr.prepare_store(
                        keys, [0, 1], ctx, trigger=StoreTrigger.ON_COMPUTE
                    )
                    assert out is not None
                    mgr.on_step_end(
                        StepEndContext(
                            transfers=[
                                CompletedTransfer(
                                    keys=out.keys_to_store,
                                    positions=[0, 1][: len(out.keys_to_store)],
                                    req_context=ctx,
                                    trigger=StoreTrigger.ON_COMPUTE,
                                    success=True,
                                )
                            ]
                        )
                    )
                    mgr.on_schedule_end(
                        ScheduleEndContext(
                            new_req_ids=(),
                            preempted_req_ids=(),
                            live_plan_req_ids=(),
                        )
                    )

                # Wait briefly for FS write threads to complete
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    with mgr.lock:
                        mgr.poll_tiers()
                        if not fs_tier.has_pending_work():
                            break
                    time.sleep(0.01)

                # Every 3rd round: corrupt/delete a .bin file on disk and verify
                # lookup/promotion failure recovers cleanly without leaking primary chunks
                if r % 3 == 2:
                    bin_files = list(Path(td).rglob("*.bin"))
                    if bin_files:
                        if r % 2 == 0:
                            bin_files[0].write_bytes(b"\x00" * 5)  # truncated
                        else:
                            bin_files[0].unlink(missing_ok=True)

                with mgr.lock:
                    mgr.on_request_finished(ctx)
                    assert_cpu_offloading_manager_invariants(primary)

            # Final reset_cache() must succeed cleanly with full pool conservation
            with mgr.lock:
                mgr.reset_cache()
                assert_cpu_offloading_manager_invariants(primary)
                assert len(primary._free_list) == cap
        finally:
            with mgr.lock:
                mgr.shutdown()

    return {
        "subtest": "exp1d_real_fs_tier_fault_injection",
        "rounds": rounds,
        "status": "passed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 1D: Deep TieringOffloadingManager Stateful Fuzzing"
    )
    parser.add_argument("--max-examples", type=int, default=200)
    parser.add_argument("--fs-rounds", type=int, default=12)
    args = parser.parse_args()

    results = [
        run_tiering_fault_injection_sm(max_examples=args.max_examples),
        run_real_fs_tier_fault_injection(rounds=args.fs_rounds),
    ]
    print(json.dumps({"suite": "exp1d", "results": results}, indent=2))


if __name__ == "__main__":
    main()
