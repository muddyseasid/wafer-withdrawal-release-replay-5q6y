"""Unit tests for lot_disposition_arbiter."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from wafer_probe_stat.blindspot_ipw_corrector import BlindspotIPWCorrector
from wafer_probe_stat.die_stream_ingest import DieStreamIngestService
from wafer_probe_stat.fab_policy_wal import FabPolicyWalStore
from wafer_probe_stat.lot_disposition_arbiter import (
    DEFAULT_RULE_REGISTRY,
    DispositionAction,
    LotDispositionArbiter,
)
from wafer_probe_stat.lot_drift_sentinel import DriftLevel, LotDriftReport
from wafer_probe_stat.wafer_scale_norm import WaferScaleNormalizer
from wafer_probe_stat.yield_logit_calibrator import YieldLogitCalibrator


class TestLotDispositionArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FabPolicyWalStore(Path(self._tmp.name) / "arb.db")
        self.policy = self.store.get_active_policy()
        self.ingestor = DieStreamIngestService()
        self.normalizer = WaferScaleNormalizer()
        self.corrector = BlindspotIPWCorrector()
        self.calibrator = YieldLogitCalibrator()
        self.arbiter = LotDispositionArbiter(policy_store=self.store)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _drift(self, level: DriftLevel = DriftLevel.STABLE, consec: int = 0) -> LotDriftReport:
        return LotDriftReport(
            lot_id="LOT-A",
            policy_version=self.policy.version,
            policy_hash=self.policy.policy_hash,
            as_of_ts=1000.0,
            window_size=4,
            drift_level=level,
            psi_score=0.02 if level == DriftLevel.STABLE else 0.35,
            js_divergence=0.01,
            yield_drop=0.0 if level == DriftLevel.STABLE else 0.12,
            mean_window_yield=0.96 if level == DriftLevel.STABLE else 0.80,
            baseline_yield=0.96,
            consecutive_alerts=consec,
            aligned_site_divergence=0.01,
        )

    def _prep_wafer(self, wafer_id: str, dies: list[dict], override_logit: float | None = None):
        batch = self.ingestor.ingest_wafer("LOT-A", wafer_id, dies, event_ts=1000.0, record_in_buffer=False)
        norm = self.normalizer.normalize_wafer(batch, self.policy)
        corr = self.corrector.correct_wafer(batch, self.policy)
        calib = self.calibrator.calibrate_wafer(norm, corr, self.policy, override_raw_logit=override_logit)
        return batch, corr, calib

    def _nominal_dies(self) -> list[dict]:
        dies = []
        for ring, n in (("center", 12), ("mid_ring", 10), ("outer_ring", 8), ("edge_bevel", 6)):
            for i in range(n):
                dies.append(
                    {
                        "die_id": f"{ring}-{i}",
                        "ring": ring,
                        "passed": True,
                        "channels": {"vth": 424.0, "iddq": 9.0, "rds": 43.0},
                    }
                )
        return dies

    def test_nominal_wafer_released_and_persisted_idempotently(self) -> None:
        batch, corr, calib = self._prep_wafer("W-NOM", self._nominal_dies())
        d1 = self.arbiter.arbitrate(
            "LOT-A", "W-NOM", batch.event_ts, batch.payload_digest, False, corr, calib, self._drift(), self.policy
        )
        d2 = self.arbiter.arbitrate(
            "LOT-A", "W-NOM", batch.event_ts, batch.payload_digest, False, corr, calib, self._drift(), self.policy
        )
        self.assertEqual(d1.action, DispositionAction.RELEASE)
        self.assertTrue(d1.persisted_new)
        self.assertFalse(d2.persisted_new)
        self.assertEqual(d1.idempotency_key, d2.idempotency_key)
        self.assertEqual(len(self.store.list_decisions(lot_id="LOT-A")), 1)

    def test_ood_wafer_blocked_despite_high_raw_score(self) -> None:
        dies = self._nominal_dies()
        for d in dies:
            d["channels"] = {"vth": 780.0, "iddq": 52.0, "rds": 180.0}
        # Force an extreme negative logit that would naively suggest 0% defect risk
        batch, corr, calib = self._prep_wafer("W-OOD", dies, override_logit=-20.0)
        self.assertTrue(calib.is_ood)
        decision = self.arbiter.arbitrate(
            "LOT-A", "W-OOD", batch.event_ts, batch.payload_digest, False, corr, calib, self._drift(), self.policy
        )
        self.assertEqual(decision.action, DispositionAction.HOLD_ENGINEERING)
        self.assertEqual(decision.matched_rule_id, "HOLD_OOD_REJECTION")

    def test_consecutive_lot_drift_triggers_stop_lot(self) -> None:
        batch, corr, calib = self._prep_wafer("W-STOP", self._nominal_dies())
        decision = self.arbiter.arbitrate(
            "LOT-A",
            "W-STOP",
            batch.event_ts,
            batch.payload_digest,
            False,
            corr,
            calib,
            self._drift(DriftLevel.ALERT, consec=2),
            self.policy,
        )
        self.assertEqual(decision.action, DispositionAction.STOP_LOT)
        self.assertIn("CONSECUTIVE_LOT_DRIFT_STOP", decision.reason_codes)

    def test_sparse_noisy_edge_preserved_by_shrinkage_avoiding_false_hold(self) -> None:
        # Healthy center/mid/outer with only 4 sparse edge dies where 1 fails (25% raw edge fail)
        dies = []
        for ring, n in (("center", 16), ("mid_ring", 12), ("outer_ring", 10)):
            for i in range(n):
                dies.append(
                    {"die_id": f"{ring}-{i}", "ring": ring, "passed": True, "channels": {"vth": 424.0, "iddq": 9.0, "rds": 43.0}}
                )
        for i in range(4):
            dies.append(
                {
                    "die_id": f"edge-{i}",
                    "ring": "edge_bevel",
                    "passed": i > 0,
                    "propensity": 0.12,
                    "channels": {"vth": 436.0, "iddq": 12.0, "rds": 48.0},
                }
            )
        batch, corr, calib = self._prep_wafer("W-EDGE-SP", dies)
        decision = self.arbiter.arbitrate(
            "LOT-A", "W-EDGE-SP", batch.event_ts, batch.payload_digest, False, corr, calib, self._drift(), self.policy
        )
        self.assertEqual(decision.action, DispositionAction.RELEASE)
        self.assertIn("EDGE_SAMPLE_SPARSE_PRESERVED", decision.reason_codes)

    def test_rule_priority_order_independent_of_registration_sequence(self) -> None:
        reversed_arbiter = LotDispositionArbiter(
            policy_store=None, rules=list(reversed(DEFAULT_RULE_REGISTRY))
        )
        dies = self._nominal_dies()
        for d in dies:
            d["channels"] = {"vth": 780.0, "iddq": 50.0, "rds": 180.0}
        batch, corr, calib = self._prep_wafer("W-ORD", dies)
        drift = self._drift(DriftLevel.ALERT, consec=3)
        d_fwd = self.arbiter.arbitrate(
            "LOT-A", "W-ORD", batch.event_ts, batch.payload_digest, False, corr, calib, drift, self.policy, persist=False
        )
        d_rev = reversed_arbiter.arbitrate(
            "LOT-A", "W-ORD", batch.event_ts, batch.payload_digest, False, corr, calib, drift, self.policy, persist=False
        )
        self.assertEqual(d_fwd.action, d_rev.action)
        self.assertEqual(d_fwd.matched_rule_id, d_rev.matched_rule_id)
        self.assertEqual(d_fwd.action, DispositionAction.STOP_LOT)

    def test_gray_zone_defect_probability_triggers_edge_retest(self) -> None:
        batch, corr, calib = self._prep_wafer("W-GRAY", self._nominal_dies(), override_logit=1.45)
        self.assertGreater(calib.calibrated_defect_prob, 0.18)
        self.assertLessEqual(calib.calibrated_defect_prob, 0.42)
        decision = self.arbiter.arbitrate(
            "LOT-A", "W-GRAY", batch.event_ts, batch.payload_digest, True, corr, calib, self._drift(), self.policy
        )
        self.assertEqual(decision.action, DispositionAction.RETEST_EDGE)
        self.assertIn("LATE_WAFER_ACCEPTED", decision.reason_codes)


if __name__ == "__main__":
    unittest.main()
