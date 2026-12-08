"""Unit tests for fab_policy_wal."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

from wafer_probe_stat.fab_policy_wal import (
    DecisionSnapshot,
    DriftCheckpoint,
    FabPolicyWalStore,
    PolicyNotFoundError,
    PolicyStatus,
    PolicyVersionConflictError,
    ReplayJobStatus,
    WaferFeatureSnapshot,
    WaferGateStatus,
)


class TestFabPolicyWal(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "fab_policy.db"
        self.store = FabPolicyWalStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_bootstrap_creates_wal_store_and_active_v1(self) -> None:
        active = self.store.get_active_policy()
        self.assertEqual(active.version, 1)
        self.assertEqual(active.status, PolicyStatus.ACTIVE)
        self.assertTrue(len(active.policy_hash) == 24)
        wal = self.store.wal_mode_status()
        self.assertEqual(wal["journal_mode"].lower(), "wal")
        self.assertTrue(wal["db_exists"])

    def test_policy_rollback_invalidates_stale_checkpoints_and_rejects_stale_version(self) -> None:
        v1 = self.store.get_active_policy()
        v2 = self.store.publish_policy(
            expected_version=1,
            patch={"calibration": {"temperature": 2.25}},
            actor="qa_eng",
            reason="raise temperature",
        )
        self.assertEqual(v2.version, 2)
        self.assertNotEqual(v2.policy_hash, v1.policy_hash)

        # Save drift checkpoint tied to v2
        self.store.save_drift_checkpoint(
            DriftCheckpoint(
                lot_id="LOT-RB",
                policy_version=v2.version,
                policy_hash=v2.policy_hash,
                last_event_ts=1200.0,
                window_count=5,
                consecutive_alerts=2,
                state={"entries": []},
                updated_ts=time.time(),
            )
        )
        self.assertIsNotNone(self.store.load_drift_checkpoint("LOT-RB", v2.version, v2.policy_hash))

        # Stale expected_version=1 must fail with optimistic lock conflict
        with self.assertRaises(PolicyVersionConflictError) as ctx:
            self.store.publish_policy(expected_version=1, patch={"calibration": {"temperature": 1.8}})
        self.assertEqual(ctx.exception.actual_version, 2)

        # Rollback from v2 to v1 restores v1 parameters under monotonic v3 and purges v2 checkpoint
        v3, purged = self.store.rollback_policy(expected_version=2, target_version=1, actor="qa_eng", reason="revert")
        self.assertEqual(v3.version, 3)
        self.assertEqual(v3.policy_hash, v1.policy_hash)
        self.assertEqual(v3.calibration["temperature"], v1.calibration["temperature"])
        self.assertEqual(purged, 1)
        self.assertIsNone(self.store.load_drift_checkpoint("LOT-RB", v2.version, v2.policy_hash))
        self.assertEqual(self.store.get_policy_version(2).status, PolicyStatus.ROLLED_BACK)

    def test_canary_publish_and_promotion_flow(self) -> None:
        v1 = self.store.get_active_policy()
        canary = self.store.publish_policy(
            expected_version=v1.version,
            patch={"drift": {"warn_psi": 0.12}},
            actor="rel_eng",
            canary=True,
        )
        self.assertEqual(canary.status, PolicyStatus.CANARY)
        self.assertEqual(self.store.get_active_policy(prefer_canary=False).version, 1)
        self.assertEqual(self.store.get_active_policy(prefer_canary=True).version, canary.version)

        promoted = self.store.promote_canary(expected_active_version=1, canary_version=canary.version)
        self.assertEqual(promoted.status, PolicyStatus.ACTIVE)
        self.assertEqual(self.store.get_active_policy().version, canary.version)

    def test_idempotent_decision_snapshot_and_retraction(self) -> None:
        snap = DecisionSnapshot(
            idempotency_key="idem-w01-v1",
            lot_id="LOT-IDEM",
            wafer_id="W01",
            event_ts=500.0,
            policy_version=1,
            policy_hash="hash1",
            action="RELEASE",
            calibrated_defect_prob=0.05,
            ipw_yield_est=0.96,
            raw_yield_est=0.97,
            drift_level="STABLE",
            is_ood=False,
            reason_codes=("CALIBRATED_RISK_LOW",),
            evidence={"ok": True},
        )
        _, created1 = self.store.record_decision_snapshot(snap)
        _, created2 = self.store.record_decision_snapshot(snap)
        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(len(self.store.list_decisions(lot_id="LOT-IDEM")), 1)

        retracted = self.store.mark_wafer_retracted("LOT-IDEM", "W01", reason="bad contact")
        self.assertEqual(retracted, 1)
        self.assertEqual(len(self.store.list_decisions(lot_id="LOT-IDEM", include_retracted=False)), 0)
        self.assertEqual(len(self.store.list_decisions(lot_id="LOT-IDEM", include_retracted=True)), 1)

    def test_missing_policy_version_raises_not_found(self) -> None:
        with self.assertRaises(PolicyNotFoundError):
            self.store.get_policy_version(999)

    def test_persistence_survives_store_reopen_and_records_audit_events(self) -> None:
        self.store.publish_policy(expected_version=1, patch={"max_lateness_sec": 600}, actor="ops")
        self.store.close()

        reopened = FabPolicyWalStore(self.db_path)
        try:
            active = reopened.get_active_policy()
            self.assertEqual(active.version, 2)
            self.assertEqual(active.max_lateness_sec, 600)
            events = reopened.list_policy_events(limit=10)
            self.assertTrue(any(e["event_type"] == "PUBLISH_ACTIVE" for e in events))
        finally:
            reopened.close()


    def _feature_snapshot(self, lot_id: str, wafer_id: str, event_ts: float) -> WaferFeatureSnapshot:
        return WaferFeatureSnapshot(
            lot_id=lot_id,
            wafer_id=wafer_id,
            event_ts=event_ts,
            site_head_id="HEAD_0",
            payload_digest=f"dig-{wafer_id}",
            is_late=False,
            policy_version=1,
            policy_hash="h1",
            eb_ipw_yield=0.95,
            raw_yield=0.96,
            mean_composite_z=0.1,
            ring_fail_rates={"center": 0.02, "mid_ring": 0.03, "outer_ring": 0.05, "edge_bevel": 0.1},
            calibrated_defect_prob=0.05,
            raw_yield_est=0.96,
            ipw_yield_est=0.955,
            total_decided_dies=30,
            edge_effective_n=6.0,
            edge_is_sparse=False,
            edge_raw_fail_rate=0.1,
            edge_prior_fail_rate=0.085,
            is_ood=False,
            ood_reasons=(),
            all_pass=False,
            all_fail=False,
        )

    def test_feature_snapshot_roundtrip_and_retraction_filter(self) -> None:
        for i in range(3):
            self.store.save_wafer_feature_snapshot(
                self._feature_snapshot("LOT-FS", f"W{i}", 100.0 + i)
            )
        self.assertEqual(len(self.store.list_wafer_feature_snapshots("LOT-FS")), 3)
        self.store.mark_feature_snapshot_retracted("LOT-FS", "W1")
        active = self.store.list_wafer_feature_snapshots("LOT-FS", include_retracted=False)
        self.assertEqual([s.wafer_id for s in active], ["W0", "W2"])
        all_rows = self.store.list_wafer_feature_snapshots("LOT-FS", include_retracted=True)
        self.assertEqual(len(all_rows), 3)
        snap = self.store.get_wafer_feature_snapshot("LOT-FS", "W0")
        self.assertAlmostEqual(snap.ring_fail_rates["edge_bevel"], 0.1)

    def test_withdrawal_registry_is_idempotent(self) -> None:
        is_new1, existing1 = self.store.register_withdrawal("LOT-W", "W1", "JOB-1", "r")
        self.assertTrue(is_new1)
        self.assertIsNone(existing1)
        is_new2, existing2 = self.store.register_withdrawal("LOT-W", "W1", "JOB-2", "r2")
        self.assertFalse(is_new2)
        self.assertEqual(existing2, "JOB-1")
        self.assertEqual(len(self.store.list_withdrawals("LOT-W")), 1)

    def test_gate_upsert_and_listing(self) -> None:
        self.store.upsert_gate("LOT-G", "W1", "JOB-1", WaferGateStatus.PROVISIONAL_HOLD)
        self.store.upsert_gate("LOT-G", "W2", "JOB-1", WaferGateStatus.RELEASABLE)
        gates = self.store.list_gates("LOT-G")
        self.assertEqual(gates["W1"], WaferGateStatus.PROVISIONAL_HOLD)
        self.assertEqual(gates["W2"], WaferGateStatus.RELEASABLE)
        self.store.clear_lot_gates("LOT-G")
        self.assertEqual(self.store.list_gates("LOT-G"), {})

    def test_decision_supersession_scoped_to_boundary(self) -> None:
        for i in range(4):
            snap = DecisionSnapshot(
                idempotency_key=f"k{i}",
                lot_id="LOT-SUP",
                wafer_id=f"W{i}",
                event_ts=100.0 + i * 100.0,
                policy_version=1,
                policy_hash="h1",
                action="RELEASE",
                calibrated_defect_prob=0.05,
                ipw_yield_est=0.95,
                raw_yield_est=0.96,
                drift_level="STABLE",
                is_ood=False,
            )
            self.store.record_decision_snapshot(snap)
        # Boundary at t=250 supersedes W2, W3 but leaves W0, W1 effective.
        count = self.store.supersede_lot_decisions_for_job("LOT-SUP", "JOB-X", 1, 250.0)
        self.assertEqual(count, 2)
        active = {d.wafer_id for d in self.store.list_active_decisions("LOT-SUP")}
        self.assertEqual(active, {"W0", "W1"})

    def test_replay_job_persistence_and_status_filter(self) -> None:
        from wafer_probe_stat.fab_policy_wal import ReplayJob

        job = ReplayJob(
            job_id="JOB-1",
            lot_id="LOT-J",
            withdrawn_wafer_id="W1",
            withdrawn_event_ts=100.0,
            policy_version=1,
            policy_hash="h1",
            status=ReplayJobStatus.RUNNING,
            recalculate_from_ts=100.0,
            last_processed_ts=300.0,
            processed_wafer_ids=("W2", "W3"),
            held_wafer_ids=("W4",),
            superseded_decision_count=3,
            replay_seq=1,
            created_ts=1.0,
            updated_ts=2.0,
        )
        self.store.save_replay_job(job)
        loaded = self.store.get_replay_job("JOB-1")
        self.assertEqual(loaded.processed_wafer_ids, ("W2", "W3"))
        self.assertEqual(
            self.store.list_replay_jobs(lot_id="LOT-J", status=ReplayJobStatus.RUNNING)[0].job_id,
            "JOB-1",
        )
        self.assertEqual(self.store.list_replay_jobs(lot_id="LOT-J", status=ReplayJobStatus.COMPLETED), [])

    def test_legacy_db_migrates_supersession_columns(self) -> None:
        # Simulate a legacy database without supersession columns, then reopen.
        self.store.close()
        import sqlite3

        conn = sqlite3.connect(str(self.db_path))
        conn.execute("ALTER TABLE decision_snapshots DROP COLUMN superseded_by_job") if False else None
        # Older DBs simply lack the columns; build one manually without them.
        conn.executescript(
            """
            CREATE TABLE decision_snapshots_legacy AS
                SELECT idempotency_key, lot_id, wafer_id, event_ts, policy_version,
                       policy_hash, action, calibrated_defect_prob, ipw_yield_est,
                       raw_yield_est, drift_level, is_ood, reason_codes_json,
                       evidence_json, retracted, created_ts
                FROM decision_snapshots;
            DROP TABLE decision_snapshots;
            ALTER TABLE decision_snapshots_legacy RENAME TO decision_snapshots;
            """
        )
        conn.commit()
        conn.close()
        reopened = FabPolicyWalStore(self.db_path)
        try:
            snap = DecisionSnapshot(
                idempotency_key="kmig",
                lot_id="LOT-MIG",
                wafer_id="W1",
                event_ts=1.0,
                policy_version=1,
                policy_hash="h1",
                action="RELEASE",
                calibrated_defect_prob=0.05,
                ipw_yield_est=0.95,
                raw_yield_est=0.96,
                drift_level="STABLE",
                is_ood=False,
            )
            reopened.record_decision_snapshot(snap)
            self.assertEqual(len(reopened.list_active_decisions("LOT-MIG")), 1)
        finally:
            reopened.close()


if __name__ == "__main__":
    unittest.main()
