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


if __name__ == "__main__":
    unittest.main()
