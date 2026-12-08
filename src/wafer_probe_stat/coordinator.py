"""End-to-end orchestrator coordinating all wafer probe statistical subsystems."""

from __future__ import annotations

from decimal import Decimal
import math
from pathlib import Path
import random
import threading
import time
import tracemalloc
from typing import Any

from wafer_probe_stat.blindspot_ipw_corrector import BlindspotIPWCorrector
from wafer_probe_stat.causal_replay_engine import CausalReplayEngine
from wafer_probe_stat.die_stream_ingest import (
    VALID_RINGS,
    DieGridView,
    DieStreamIngestService,
    parse_utc_timestamp,
)
from wafer_probe_stat.fab_policy_wal import (
    FabPolicyWalStore,
    ReplayJobStatus,
    WaferFeatureSnapshot,
)
from wafer_probe_stat.lot_disposition_arbiter import LotDispositionArbiter
from wafer_probe_stat.lot_drift_sentinel import LotDriftSentinel
from wafer_probe_stat.radial_moments_engine import (
    RadialMomentsEngine,
    RunningMomentAccumulator,
    align_cluster_labels,
)
from wafer_probe_stat.wafer_scale_norm import WaferScaleNormalizer
from wafer_probe_stat.yield_logit_calibrator import (
    YieldLogitCalibrator,
    safe_logistic,
    safe_logsumexp,
    safe_softmax,
)


def _generate_synthetic_wafer(
    rng: random.Random,
    lot_id: str,
    wafer_id: str,
    event_ts: float,
    edge_fail_prob: float = 0.08,
    center_fail_prob: float = 0.02,
    vth_shift: float = 0.0,
    iddq_shift: float = 0.0,
    edge_die_count: int = 4,
    include_stuck: bool = False,
    include_missing: bool = False,
    site_head_id: str = "HEAD_0",
    compact_profile: bool = False,
) -> dict[str, Any]:
    dies: list[dict[str, Any]] = []
    ring_plan = (
        [
            ("center", 2, 0.92, center_fail_prob, 420.0, 8.5, 42.0),
            ("mid_ring", 2, 0.68, center_fail_prob * 1.2, 423.0, 9.0, 43.0),
            ("outer_ring", 1, 0.28, (center_fail_prob + edge_fail_prob) * 0.5, 428.0, 10.2, 45.0),
            ("edge_bevel", max(1, edge_die_count), 0.12, edge_fail_prob, 436.0, 12.0, 48.0),
        ]
        if compact_profile
        else [
            ("center", 8, 0.92, center_fail_prob, 420.0, 8.5, 42.0),
            ("mid_ring", 6, 0.68, center_fail_prob * 1.2, 423.0, 9.0, 43.0),
            ("outer_ring", 4, 0.28, (center_fail_prob + edge_fail_prob) * 0.5, 428.0, 10.2, 45.0),
            ("edge_bevel", edge_die_count, 0.12, edge_fail_prob, 436.0, 12.0, 48.0),
        ]
    )
    idx = 0
    for ring, count, prop, fprob, base_vth, base_iddq, base_rds in ring_plan:
        for k in range(count):
            idx += 1
            passed = rng.random() >= fprob
            vth_val = base_vth + vth_shift + rng.gauss(0.0, 6.0)
            iddq_val = max(0.2, base_iddq + iddq_shift + rng.gauss(0.0, 0.7))
            rds_val = max(1.0, base_rds + rng.gauss(0.0, 1.5))
            # Mix units to exercise canonical unit normalization
            use_volts = (idx % 3 == 0)
            dies.append(
                {
                    "die_id": f"{wafer_id}-D{idx:03d}",
                    "x": idx % 10,
                    "y": idx // 10,
                    "ring": ring,
                    "passed": passed,
                    "propensity": prop,
                    "site_head_id": site_head_id,
                    "channels": {
                        "vth": vth_val / 1000.0 if use_volts else vth_val,
                        "iddq": iddq_val,
                        "rds": rds_val,
                    },
                    "units": {
                        "vth": "V" if use_volts else "mV",
                        "iddq": "uA",
                        "rds": "ohm",
                    },
                }
            )
    if include_stuck:
        dies.append(
            {
                "die_id": f"{wafer_id}-STUCK",
                "x": 9,
                "y": 9,
                "ring": "edge_bevel",
                "passed": False,
                "propensity": 0.12,
                "site_head_id": site_head_id,
                "channels": {"vth": -9999.0, "iddq": 99999.0, "rds": 45.0},
            }
        )
    if include_missing:
        dies.append(
            {
                "die_id": f"{wafer_id}-SKIP",
                "x": 8,
                "y": 9,
                "ring": "outer_ring",
                "passed": None,
                "propensity": 0.28,
                "site_head_id": site_head_id,
                "channels": {"vth": "SKIP", "iddq": None, "rds": "-"},
            }
        )
    return {
        "lot_id": lot_id,
        "wafer_id": wafer_id,
        "event_ts": event_ts,
        "arrival_ts": event_ts + 5.0,
        "site_head_id": site_head_id,
        "dies": dies,
    }


class WaferProbeCoordinator:
    """Cohesive façade chaining all 8 wafer probe statistical modules with shared WAL policy state."""

    def __init__(self, data_dir: str | Path, config_path: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "wafer_probe.db"
        # Serializes multi-step evaluate/withdraw/replay flows so a concurrent
        # policy publish can never split one release across two baseline versions.
        self._mutation_lock = threading.RLock()
        self.policy_store = FabPolicyWalStore(self.db_path, config_path=config_path)
        active = self.policy_store.get_active_policy()
        self.ingestor = DieStreamIngestService(max_lateness_sec=active.max_lateness_sec)
        self.moments_engine = RadialMomentsEngine()
        self.normalizer = WaferScaleNormalizer()
        self.ipw_corrector = BlindspotIPWCorrector()
        self.calibrator = YieldLogitCalibrator()
        self.drift_sentinel = LotDriftSentinel(policy_store=self.policy_store)
        self.arbiter = LotDispositionArbiter(policy_store=self.policy_store)
        configured_quota = self._read_hold_quota(active)
        self.replay_engine = CausalReplayEngine(
            policy_store=self.policy_store,
            arbiter=self.arbiter,
            hold_quota=configured_quota,
        )

    @staticmethod
    def _read_hold_quota(policy) -> int:
        raw = policy.disposition.get("replay_hold_quota", 3)
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            return 3

    def close(self) -> None:
        self.policy_store.close()

    def _invalidate_downstream_caches(self) -> None:
        self.normalizer.invalidate_cache()
        self.ipw_corrector.invalidate_cache()
        self.calibrator.invalidate_cache()
        active = self.policy_store.get_active_policy()
        self.ingestor.max_lateness_sec = float(active.max_lateness_sec)
        self.drift_sentinel.purge_stale_states(active)

    def get_active_policy(self, prefer_canary: bool = False) -> dict[str, Any]:
        return self.policy_store.get_active_policy(prefer_canary=prefer_canary).to_dict()

    def list_policy_versions(self) -> list[dict[str, Any]]:
        return [bundle.to_dict() for bundle in self.policy_store.list_policy_versions()]

    def publish_policy(
        self,
        expected_version: int,
        patch: dict[str, Any],
        actor: str = "engineer",
        canary: bool = False,
        reason: str = "",
    ) -> dict[str, Any]:
        with self._mutation_lock:
            bundle = self.policy_store.publish_policy(
                expected_version=expected_version,
                patch=patch,
                actor=actor,
                canary=canary,
                reason=reason,
            )
            purged_lots = 0
            if not canary:
                self.normalizer.invalidate_cache()
                self.ipw_corrector.invalidate_cache()
                self.calibrator.invalidate_cache()
                self.ingestor.max_lateness_sec = float(bundle.max_lateness_sec)
                purged_lots = self.drift_sentinel.purge_stale_states(bundle)
            self.replay_engine = CausalReplayEngine(
                policy_store=self.policy_store,
                arbiter=self.arbiter,
                hold_quota=self._read_hold_quota(bundle),
            )
            return {"policy": bundle.to_dict(), "purged_lot_caches": purged_lots}

    def rollback_policy(
        self,
        expected_version: int,
        target_version: int,
        actor: str = "engineer",
        reason: str = "",
    ) -> dict[str, Any]:
        with self._mutation_lock:
            restored, purged_db = self.policy_store.rollback_policy(
                expected_version=expected_version,
                target_version=target_version,
                actor=actor,
                reason=reason,
            )
            self.normalizer.invalidate_cache()
            self.ipw_corrector.invalidate_cache()
            self.calibrator.invalidate_cache()
            self.ingestor.max_lateness_sec = float(restored.max_lateness_sec)
            purged_mem = self.drift_sentinel.purge_stale_states(restored)
            self.replay_engine = CausalReplayEngine(
                policy_store=self.policy_store,
                arbiter=self.arbiter,
                hold_quota=self._read_hold_quota(restored),
            )
            return {
                "policy": restored.to_dict(),
                "purged_db_checkpoints": purged_db,
                "purged_mem_caches": purged_mem,
            }

    def _evaluate_wafer_core(
        self,
        payload: dict[str, Any],
        prefer_canary: bool = False,
        persist: bool = True,
    ) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
        lot_id = str(payload["lot_id"])
        wafer_id = str(payload["wafer_id"])
        event_ts = payload.get("event_ts", time.time())
        arrival_ts = payload.get("arrival_ts")
        site_head_id = str(payload.get("site_head_id", "HEAD_0"))
        dies = payload.get("dies") or []

        policy = self.policy_store.get_active_policy(prefer_canary=prefer_canary)
        batch = self.ingestor.ingest_wafer(
            lot_id=lot_id,
            wafer_id=wafer_id,
            dies=dies,
            event_ts=event_ts,
            arrival_ts=arrival_ts,
            site_head_id=site_head_id,
        )
        moments = self.moments_engine.summarize_wafer(batch)
        norm = self.normalizer.normalize_wafer(batch, policy, moments=moments)
        yield_corr = self.ipw_corrector.correct_wafer(batch, policy, moments=moments)
        calib = self.calibrator.calibrate_wafer(norm, yield_corr, policy)
        drift = self.drift_sentinel.observe_wafer(
            lot_id=lot_id,
            wafer_id=wafer_id,
            event_ts=batch.event_ts,
            site_head_id=site_head_id,
            norm_result=norm,
            yield_corr=yield_corr,
            calib_result=calib,
            policy=policy,
            persist_checkpoint=persist,
        )
        decision = self.arbiter.arbitrate(
            lot_id=lot_id,
            wafer_id=wafer_id,
            event_ts=batch.event_ts,
            payload_digest=batch.payload_digest,
            is_late=batch.is_late,
            yield_corr=yield_corr,
            calib_result=calib,
            drift_report=drift,
            policy=policy,
            persist=persist,
        )
        return policy, batch, moments, norm, yield_corr, calib, drift, decision

    def evaluate_wafer(
        self,
        payload: dict[str, Any],
        prefer_canary: bool = False,
        persist: bool = True,
    ) -> dict[str, Any]:
        with self._mutation_lock:
            policy, batch, moments, norm, yield_corr, calib, drift, decision = (
                self._evaluate_wafer_core(
                    payload=payload, prefer_canary=prefer_canary, persist=persist
                )
            )
            if persist:
                self._persist_feature_snapshot(
                    policy=policy,
                    batch=batch,
                    norm=norm,
                    yield_corr=yield_corr,
                    calib=calib,
                )
            return {
                "ok": True,
                "policy_version": policy.version,
                "policy_hash": policy.policy_hash,
                "wafer": batch.to_summary_dict(),
                "moments": moments.to_dict(),
                "normalization": norm.to_dict(),
                "yield_correction": yield_corr.to_dict(),
                "calibration": calib.to_dict(),
                "drift": drift.to_dict(),
                "decision": decision.to_dict(),
            }

    def _persist_feature_snapshot(self, policy, batch, norm, yield_corr, calib) -> None:
        edge_est = yield_corr.ring_estimates["edge_bevel"]
        ring_fail_rates = {
            ring: yield_corr.ring_estimates[ring].shrunk_fail_rate for ring in VALID_RINGS
        }
        upstream = set(yield_corr.reason_codes)
        upstream.update(calib.ood_reasons)
        snapshot = WaferFeatureSnapshot(
            lot_id=batch.lot_id,
            wafer_id=batch.wafer_id,
            event_ts=float(batch.event_ts),
            site_head_id=batch.site_head_id,
            payload_digest=batch.payload_digest,
            is_late=batch.is_late,
            policy_version=policy.version,
            policy_hash=policy.policy_hash,
            eb_ipw_yield=yield_corr.eb_ipw_yield_est,
            raw_yield=yield_corr.raw_yield_est,
            mean_composite_z=norm.wafer_composite_score,
            ring_fail_rates=ring_fail_rates,
            calibrated_defect_prob=calib.calibrated_defect_prob,
            raw_yield_est=yield_corr.raw_yield_est,
            ipw_yield_est=yield_corr.ipw_yield_est,
            total_decided_dies=yield_corr.total_decided_dies,
            edge_effective_n=yield_corr.edge_effective_n,
            edge_is_sparse=edge_est.is_sparse,
            edge_raw_fail_rate=edge_est.raw_fail_rate,
            edge_prior_fail_rate=edge_est.prior_fail_rate,
            is_ood=calib.is_ood,
            ood_reasons=tuple(calib.ood_reasons),
            all_pass=yield_corr.total_decided_dies > 0 and yield_corr.raw_fail_rate <= 1e-12,
            all_fail=yield_corr.total_decided_dies > 0 and yield_corr.raw_fail_rate >= 1.0 - 1e-12,
            upstream_reasons=tuple(sorted(upstream)),
            created_ts=time.time(),
        )
        self.policy_store.save_wafer_feature_snapshot(snapshot)

    def withdraw_wafer(self, lot_id: str, wafer_id: str, reason: str = "") -> dict[str, Any]:
        """Withdraw a mis-measured wafer and run its causal replay atomically.

        Repeated withdrawal of the same wafer is idempotent: the original replay
        job is returned and the withdrawal never applies twice.
        """
        with self._mutation_lock:
            policy = self.policy_store.get_active_policy()
            notice = self.ingestor.withdraw_wafer(lot_id, wafer_id)
            job, hold_plan, is_new, retracted_rows = self.replay_engine.register_withdrawal(
                lot_id=lot_id, wafer_id=wafer_id, policy=policy, reason=reason
            )
            if is_new:
                report = self.replay_engine.replay_lot(job.job_id, policy=policy)
            else:
                # Idempotent repeat: surface the current state without replaying.
                report = self._summarize_existing_job(job, policy)
            # Align the in-memory drift sentinel with the post-replay entries so
            # subsequent lot summaries reflect the withdrawn wafer's removal.
            self._sync_sentinel_to_replay(job)
            updated_drift = self.drift_sentinel.evaluate_as_of(
                lot_id,
                as_of_ts=time.time() + 1e9,
                policy=self.policy_store.get_policy_version(job.policy_version),
            )
            return {
                "ok": True,
                "lot_id": lot_id,
                "wafer_id": wafer_id,
                "idempotent": not is_new,
                "found_in_ingest": notice.found,
                "removed_from_drift": is_new,
                "retracted_snapshots": retracted_rows,
                "job_id": job.job_id,
                "replay_seq": job.replay_seq,
                "affected_wafer_ids": list(notice.affected_wafer_ids),
                "hold_plan": hold_plan.to_dict(),
                "replay": report.to_dict() if hasattr(report, "to_dict") else report,
                "updated_drift": updated_drift.to_dict(),
            }

    def resume_replay(self, job_id: str, step_budget: int | None = None) -> dict[str, Any]:
        """Resume an interrupted replay, optionally processing a bounded suffix."""
        with self._mutation_lock:
            job = self.policy_store.get_replay_job(job_id)
            if job is None:
                raise KeyError(f"Replay job {job_id} not found")
            policy = self.policy_store.get_policy_version(job.policy_version)
            report = self.replay_engine.replay_lot(
                job_id, policy=policy, step_budget=step_budget
            )
            self._sync_sentinel_to_replay(job)
            return {"ok": True, "replay": report.to_dict()}

    def get_replay_job(self, job_id: str) -> dict[str, Any]:
        job = self.policy_store.get_replay_job(job_id)
        if job is None:
            raise KeyError(f"Replay job {job_id} not found")
        return job.to_dict()

    def list_replay_jobs(self, lot_id: str | None = None) -> list[dict[str, Any]]:
        status = None
        jobs = self.policy_store.list_replay_jobs(lot_id=lot_id, status=status)
        return [j.to_dict() for j in jobs]

    def _summarize_existing_job(self, job, policy):
        return self.replay_engine.replay_lot(job.job_id, policy=policy, step_budget=0)

    def _sync_sentinel_to_replay(self, job) -> None:
        """Rebuild the in-memory drift sentinel from retained feature snapshots."""
        policy = self.policy_store.get_policy_version(job.policy_version)
        entries = self.replay_engine.build_retained_drift_entries(job.lot_id, policy)
        self.drift_sentinel.clear_lot_state(job.lot_id)
        target = self.drift_sentinel._ensure_lot_synced(job.lot_id, policy)
        target.clear()
        target.update(entries)
        if target:
            latest_ts = max(e.event_ts for e in target.values())
            report = self.drift_sentinel.evaluate_as_of(
                job.lot_id, as_of_ts=latest_ts, policy=policy
            )
            self.drift_sentinel._persist_checkpoint(job.lot_id, policy, target, report)

    def get_release_manifest(self, lot_id: str) -> dict[str, Any]:
        """Report the wafers that may still be released after withdrawals/replays."""
        with self._mutation_lock:
            policy = self.policy_store.get_active_policy()
            manifest = self.replay_engine.build_release_manifest(lot_id, policy)
            return {"ok": True, "manifest": manifest.to_dict()}

    def get_lot_summary(self, lot_id: str, as_of_ts: float | str | None = None) -> dict[str, Any]:
        with self._mutation_lock:
            policy = self.policy_store.get_active_policy()
            cutoff = parse_utc_timestamp(as_of_ts) if as_of_ts is not None else time.time() + 1e9
            drift = self.drift_sentinel.evaluate_as_of(lot_id, as_of_ts=cutoff, policy=policy)
            decisions = self.policy_store.list_active_decisions(lot_id=lot_id)
            manifest = self.replay_engine.build_release_manifest(lot_id, policy)
            open_jobs = self.policy_store.list_replay_jobs(
                lot_id=lot_id, status=ReplayJobStatus.RUNNING
            ) + self.policy_store.list_replay_jobs(lot_id=lot_id, status=ReplayJobStatus.PENDING)
            return {
                "ok": True,
                "lot_id": lot_id,
                "policy_version": policy.version,
                "policy_hash": policy.policy_hash,
                "drift": drift.to_dict(),
                "active_decision_count": len(decisions),
                "latest_decision": decisions[-1].to_dict() if decisions else None,
                "release_manifest": manifest.to_dict(),
                "open_replay_job_ids": [j.job_id for j in open_jobs],
            }

    def list_decisions(
        self,
        lot_id: str | None = None,
        include_retracted: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        return [
            snap.to_dict()
            for snap in self.policy_store.list_decisions(
                lot_id=lot_id, include_retracted=include_retracted, limit=limit
            )
        ]

    def run_demo(self) -> dict[str, Any]:
        rng = random.Random(202612)
        base_ts = 1765180800.0
        lot_id = "LOT-CP28-DEMO"

        nominal_payload = _generate_synthetic_wafer(
            rng, lot_id, "WAF-001", base_ts, edge_fail_prob=0.06, center_fail_prob=0.01,
            include_stuck=True, include_missing=True,
        )
        edge_bias_payload = _generate_synthetic_wafer(
            rng, lot_id, "WAF-002", base_ts + 60.0, edge_fail_prob=0.65, center_fail_prob=0.01,
            edge_die_count=6,
        )
        ood_payload = _generate_synthetic_wafer(
            rng, lot_id, "WAF-003", base_ts + 120.0, edge_fail_prob=0.05, center_fail_prob=0.02,
            vth_shift=160.0, iddq_shift=22.0,
        )

        r1 = self.evaluate_wafer(nominal_payload)
        r2 = self.evaluate_wafer(edge_bias_payload)
        r3 = self.evaluate_wafer(ood_payload)

        # Publish policy v2, evaluate a wafer under v2, then rollback to v1 to verify checkpoint purge
        v1 = self.policy_store.get_active_policy()
        pub = self.publish_policy(
            expected_version=v1.version,
            patch={"calibration": {"temperature": 1.55}},
            actor="demo_runner",
            reason="temperature retune",
        )
        v2_probe_payload = _generate_synthetic_wafer(
            rng, lot_id, "WAF-004-V2", base_ts + 180.0, edge_fail_prob=0.05, center_fail_prob=0.01
        )
        self.evaluate_wafer(v2_probe_payload)
        rb = self.rollback_policy(
            expected_version=pub["policy"]["version"],
            target_version=v1.version,
            actor="demo_runner",
            reason="restore baseline",
        )

        # Withdraw the OOD wafer and verify causal drift summary
        wd = self.withdraw_wafer(lot_id, "WAF-003", reason="probe card mis-seated")

        return {
            "ok": True,
            "lot_id": lot_id,
            "decisions": [
                {
                    "wafer_id": res["wafer"]["wafer_id"],
                    "action": res["decision"]["action"],
                    "raw_yield": res["yield_correction"]["raw_yield_est"],
                    "ipw_yield": res["yield_correction"]["ipw_yield_est"],
                    "eb_ipw_yield": res["yield_correction"]["eb_ipw_yield_est"],
                    "calibrated_defect_prob": res["calibration"]["calibrated_defect_prob"],
                    "is_ood": res["calibration"]["is_ood"],
                }
                for res in (r1, r2, r3)
            ],
            "policy_transition": {
                "initial_version": v1.version,
                "published_version": pub["policy"]["version"],
                "rolled_back_version": rb["policy"]["version"],
                "purged_db_checkpoints": rb["purged_db_checkpoints"],
            },
            "withdrawal": {
                "wafer_id": wd["wafer_id"],
                "retracted_snapshots": wd["retracted_snapshots"],
                "updated_drift_level": wd["updated_drift"]["drift_level"],
            },
            "wal_status": self.policy_store.wal_mode_status(),
        }

    def run_bench(self, items: int = 600) -> dict[str, Any]:
        count = max(1, int(items))
        rng = random.Random(9516)
        base_ts = 1765200000.0
        latencies_ms: list[float] = []
        total_dies = 0

        payloads = [
            _generate_synthetic_wafer(
                rng,
                lot_id=f"LOT-BENCH-{i // 50:03d}",
                wafer_id=f"WAF-B{i:05d}",
                event_ts=base_ts + i * 10.0,
                edge_fail_prob=0.07 if i % 7 else 0.35,
                center_fail_prob=0.015,
                edge_die_count=1,
                compact_profile=True,
            )
            for i in range(count)
        ]

        tracemalloc.start()
        t_start = time.perf_counter()
        for i, payload in enumerate(payloads):
            total_dies += len(payload["dies"])
            t0 = time.perf_counter()
            self._evaluate_wafer_core(payload, persist=(i % 20 == 0))
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        wall_sec = time.perf_counter() - t_start
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies_ms.sort()
        p50 = latencies_ms[int(0.50 * (count - 1))]
        p95 = latencies_ms[int(0.95 * (count - 1))]
        p99 = latencies_ms[int(0.99 * (count - 1))]
        return {
            "ok": True,
            "items": count,
            "total_dies": total_dies,
            "wall_time_sec": round(wall_sec, 6),
            "throughput_wafers_per_sec": round(count / max(wall_sec, 1e-9), 2),
            "throughput_dies_per_sec": round(total_dies / max(wall_sec, 1e-9), 2),
            "latency_ms": {
                "mean": round(math.fsum(latencies_ms) / count, 4),
                "p50": round(p50, 4),
                "p95": round(p95, 4),
                "p99": round(p99, 4),
            },
            "memory_kb": {
                "current": round(current_bytes / 1024.0, 2),
                "peak": round(peak_bytes / 1024.0, 2),
            },
        }

    def run_replay_check(self, wafers: int = 30, seed: int = 20261208) -> dict[str, Any]:
        """Drive out-of-order replay vs full recompute and assert equivalence/budget."""
        rng = random.Random(seed)
        lot_id = "LOT-REPLAY-CHECK"
        base_ts = 1765300000.0
        bad_index = max(1, wafers // 4)
        for i in range(wafers):
            fail_prob = 0.85 if i == bad_index else (0.04 + 0.01 * (i % 4))
            payload = _generate_synthetic_wafer(
                rng,
                lot_id,
                f"WAF-RC-{i:03d}",
                base_ts + i * 30.0,
                edge_fail_prob=fail_prob,
                center_fail_prob=0.02,
                edge_die_count=2,
                compact_profile=True,
            )
            self.evaluate_wafer(payload)
        policy = self.policy_store.get_active_policy()
        result = self.replay_engine.verify_replay_against_full_recompute(
            lot_id, f"WAF-RC-{bad_index:03d}", policy
        )
        return {"ok": bool(result["terminal_state_identical"]), **result}

    def run_fuzz(self, seed: int = 42, iterations: int = 40) -> dict[str, Any]:
        rng = random.Random(seed)
        iters = max(1, int(iterations))
        policy = self.policy_store.get_active_policy()

        failures: list[str] = []
        stuck_quarantined = 0
        extreme_logit_checks = 0
        chunk_equiv_checks = 0
        high_offset_checks = 0
        strided_grid_checks = 0
        cluster_align_checks = 0

        for step in range(iters):
            # 1. Extreme logit overflow/underflow checks
            extreme_vals = [rng.choice([-1000.0, -500.0, 0.0, 500.0, 1000.0]) + rng.uniform(-5.0, 5.0) for _ in range(5)]
            sm = safe_softmax(extreme_vals)
            lse = safe_logsumexp(extreme_vals)
            sig = safe_logistic(extreme_vals[0])
            if not (math.isfinite(lse) and math.isfinite(sig) and abs(math.fsum(sm) - 1.0) < 1e-9):
                failures.append(f"iter={step}: non-finite probability transform")
            extreme_logit_checks += 1

            # 2. High-offset 1e9 + eps variance & permutation/chunk equivalence
            base_offset = Decimal("1000000000")
            eps_list = [Decimal(f"{rng.uniform(-2.0, 2.0):.4f}") for _ in range(25)]
            dec_vals = [base_offset + e for e in eps_list]
            dec_mean = sum(dec_vals) / Decimal(len(dec_vals))
            dec_var = sum((x - dec_mean) ** 2 for x in dec_vals) / Decimal(len(dec_vals) - 1)
            float_vals = [float(x) for x in dec_vals]

            acc_full = RunningMomentAccumulator("vth_mv")
            acc_full.update_many(float_vals)
            snap_full = acc_full.snapshot()

            shuffled = list(float_vals)
            rng.shuffle(shuffled)
            split_pt = rng.randint(1, len(shuffled) - 1)
            acc_a = RunningMomentAccumulator("vth_mv")
            acc_b = RunningMomentAccumulator("vth_mv")
            acc_a.update_many(shuffled[:split_pt])
            acc_b.update_many(shuffled[split_pt:])
            from wafer_probe_stat.radial_moments_engine import merge_channel_moments

            merged = merge_channel_moments(acc_a.snapshot(), acc_b.snapshot())
            if abs(snap_full.sample_variance - float(dec_var)) > 1e-5:
                failures.append(f"iter={step}: high-offset variance mismatch")
            if abs(snap_full.sample_variance - merged.sample_variance) > 1e-6:
                failures.append(f"iter={step}: chunk/permutation variance drift")
            high_offset_checks += 1
            chunk_equiv_checks += 1

            # 3. Strided transposed wafer grid equivalence + stuck sentinel quarantine
            rows, cols = 4, 5
            cells = [
                {
                    "passed": (r + c) % 4 != 0,
                    "channels": {
                        "vth": -9999.0 if (r == 0 and c == 0 and step % 2 == 0) else 420.0 + r * 3.0 + c,
                        "iddq": 8.5 + c * 0.4,
                        "rds": 42.0 + r,
                    },
                }
                for r in range(rows)
                for c in range(cols)
            ]
            row_view = DieGridView(cells, rows=rows, cols=cols, row_stride=cols, col_stride=1, offset=0)
            transposed_buf = [cells[r * cols + c] for c in range(cols) for r in range(rows)]
            col_view = DieGridView(transposed_buf, rows=rows, cols=cols, row_stride=1, col_stride=rows, offset=0)
            b1 = self.ingestor.ingest_grid_view("LOT-FUZZ", f"W-{step}-A", row_view, 1765200000.0 + step, record_in_buffer=False)
            b2 = self.ingestor.ingest_grid_view("LOT-FUZZ", f"W-{step}-B", col_view, 1765200000.0 + step, record_in_buffer=False)
            m1 = self.moments_engine.summarize_wafer(b1)
            m2 = self.moments_engine.summarize_wafer(b2)
            stuck_quarantined += b1.stuck_die_count
            if abs(m1.overall_channels["vth_mv"].mean - m2.overall_channels["vth_mv"].mean) > 1e-9:
                failures.append(f"iter={step}: strided grid mean mismatch")
            strided_grid_checks += 1

            # 4. Affine invariance + permutation-invariant cluster alignment
            inv = self.normalizer.verify_affine_invariance(
                b1, policy, channel="vth_mv", scale_factor=rng.uniform(0.5, 50.0), shift_offset=rng.uniform(-500.0, 500.0)
            )
            if not inv.is_invariant:
                failures.append(f"iter={step}: affine invariance violated")

            ref_labels = [rng.randint(0, 3) for _ in range(20)]
            perm = [0, 1, 2, 3]
            rng.shuffle(perm)
            permuted_labels = [perm[lbl] for lbl in ref_labels]
            align = align_cluster_labels(ref_labels, permuted_labels)
            if align.accuracy < 1.0 - 1e-12:
                failures.append(f"iter={step}: cluster permutation alignment failed")
            cluster_align_checks += 1

        return {
            "ok": len(failures) == 0,
            "seed": seed,
            "iterations": iters,
            "invariant_failures": len(failures),
            "failure_details": failures[:5],
            "checks": {
                "extreme_logit_checks": extreme_logit_checks,
                "high_offset_checks": high_offset_checks,
                "chunk_equiv_checks": chunk_equiv_checks,
                "strided_grid_checks": strided_grid_checks,
                "cluster_align_checks": cluster_align_checks,
                "stuck_dies_quarantined": stuck_quarantined,
            },
        }
