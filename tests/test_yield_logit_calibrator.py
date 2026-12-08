"""Unit tests for yield_logit_calibrator."""

from __future__ import annotations

from decimal import Decimal
import math
from pathlib import Path
import random
import tempfile
import unittest

from wafer_probe_stat.blindspot_ipw_corrector import BlindspotIPWCorrector
from wafer_probe_stat.die_stream_ingest import DieStreamIngestService
from wafer_probe_stat.fab_policy_wal import FabPolicyWalStore
from wafer_probe_stat.wafer_scale_norm import WaferScaleNormalizer
from wafer_probe_stat.yield_logit_calibrator import (
    YieldLogitCalibrator,
    fit_temperature_and_monotone,
    safe_logistic,
    safe_logsumexp,
    safe_softmax,
)


class TestYieldLogitCalibrator(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FabPolicyWalStore(Path(self._tmp.name) / "cal.db")
        self.policy = self.store.get_active_policy()
        self.ingestor = DieStreamIngestService()
        self.normalizer = WaferScaleNormalizer()
        self.corrector = BlindspotIPWCorrector()
        self.calibrator = YieldLogitCalibrator()

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _build_wafer_inputs(self, wafer_id: str, vth: float, iddq: float, passed: bool, full_rings: bool = True):
        rings = ("center", "mid_ring", "outer_ring", "edge_bevel") if full_rings else ("edge_bevel",)
        dies = []
        for idx, ring in enumerate(rings):
            for k in range(4):
                dies.append(
                    {
                        "die_id": f"{wafer_id}-{ring}-{k}",
                        "ring": ring,
                        "passed": passed,
                        "channels": {"vth": vth + idx, "iddq": iddq, "rds": 43.0},
                    }
                )
        batch = self.ingestor.ingest_wafer("LOT-CAL", wafer_id, dies, event_ts=100.0, record_in_buffer=False)
        norm = self.normalizer.normalize_wafer(batch, self.policy)
        corr = self.corrector.correct_wafer(batch, self.policy)
        return norm, corr

    def test_extreme_logits_no_overflow_underflow(self) -> None:
        self.assertEqual(safe_logistic(1000.0), 1.0)
        self.assertEqual(safe_logistic(-1000.0), 0.0)
        self.assertAlmostEqual(safe_logistic(0.0), 0.5, places=12)

        # High-precision Decimal oracle comparison for shifted large logits
        pos_logits = [1000.0, 1001.5, 999.0]
        neg_logits = [-1000.0, -998.5, -1001.0]
        sm_pos = safe_softmax(pos_logits)
        sm_neg = safe_softmax(neg_logits)
        lse_pos = safe_logsumexp(pos_logits)
        lse_neg = safe_logsumexp(neg_logits)

        self.assertTrue(math.isfinite(lse_pos) and math.isfinite(lse_neg))
        self.assertAlmostEqual(sum(sm_pos), 1.0, places=12)
        self.assertAlmostEqual(sum(sm_neg), 1.0, places=12)

        # Compare softmax against exact Decimal shift oracle
        dec_shift = [Decimal("0.0"), Decimal("1.5"), Decimal("-1.0")]
        exps = [d.exp() for d in dec_shift]
        total = sum(exps)
        expected_probs = [float(e / total) for e in exps]
        for got, exp_p in zip(sm_pos, expected_probs):
            self.assertAlmostEqual(got, exp_p, places=9)
        for got, exp_p in zip(sm_neg, expected_probs):
            self.assertAlmostEqual(got, exp_p, places=9)

        # Calibration with extreme override logit must stay finite
        norm, corr = self._build_wafer_inputs("W-EXT", 422.0, 8.8, True)
        res_hi = self.calibrator.calibrate_wafer(norm, corr, self.policy, override_raw_logit=1200.0)
        res_lo = self.calibrator.calibrate_wafer(norm, corr, self.policy, override_raw_logit=-1200.0)
        self.assertTrue(math.isfinite(res_hi.calibrated_defect_prob))
        self.assertTrue(math.isfinite(res_lo.calibrated_defect_prob))
        self.assertGreater(res_hi.calibrated_defect_prob, res_lo.calibrated_defect_prob)

    def test_calibration_reduces_ece_and_rejects_ood(self) -> None:
        # Overconfident uncalibrated logits (scaled by 3.5x and biased)
        rng = random.Random(515)
        logits = []
        labels = []
        for _ in range(180):
            true_z = rng.gauss(0.0, 1.4)
            true_p = safe_logistic(true_z)
            y = 1 if rng.random() < true_p else 0
            overconf_logit = true_z * 3.5 + 1.1
            logits.append(overconf_logit)
            labels.append(y)

        fit = fit_temperature_and_monotone(logits, labels)
        self.assertGreater(fit.fitted_temperature, 1.8)
        self.assertLess(fit.ece_after, fit.ece_before * 0.6)
        self.assertLess(fit.brier_after, fit.brier_before)

        # Synthetic OOD wafer with severe electrical excursion must be rejected even if passed=True
        norm_ood, corr_ood = self._build_wafer_inputs("W-OOD", 750.0, 48.0, True)
        res_ood = self.calibrator.calibrate_wafer(norm_ood, corr_ood, self.policy, override_raw_logit=-15.0)
        self.assertTrue(res_ood.is_ood)
        self.assertIn("OOD_ENERGY_EXCEEDED", res_ood.ood_reasons)
        self.assertGreaterEqual(res_ood.calibrated_defect_prob, 0.55)

    def test_low_ring_coverage_triggers_ood_rejection(self) -> None:
        norm, corr = self._build_wafer_inputs("W-COV", 435.0, 11.5, True, full_rings=False)
        res = self.calibrator.calibrate_wafer(norm, corr, self.policy)
        self.assertTrue(res.is_ood)
        self.assertIn("RING_COVERAGE_TOO_LOW", res.ood_reasons)

    def test_nominal_wafer_calibrated_low_risk_and_not_ood(self) -> None:
        norm, corr = self._build_wafer_inputs("W-OK", 422.0, 8.6, True, full_rings=True)
        res = self.calibrator.calibrate_wafer(norm, corr, self.policy)
        self.assertFalse(res.is_ood)
        self.assertLess(res.calibrated_defect_prob, 0.18)
        self.assertAlmostEqual(sum(res.mode_probs.values()), 1.0, places=9)

    def test_single_vs_batch_calibration_invariance(self) -> None:
        pair1 = self._build_wafer_inputs("W-B1", 422.0, 8.6, True)
        pair2 = self._build_wafer_inputs("W-B2", 460.0, 15.0, False)
        pair3 = self._build_wafer_inputs("W-B3", 720.0, 45.0, True)
        single = [self.calibrator.calibrate_wafer(n, c, self.policy) for n, c in (pair1, pair2, pair3)]
        batched = self.calibrator.calibrate_batch([pair1, pair2, pair3], self.policy)
        for s, b in zip(single, batched):
            self.assertAlmostEqual(s.calibrated_defect_prob, b.calibrated_defect_prob, places=12)
            self.assertEqual(s.is_ood, b.is_ood)
            self.assertEqual(s.dominant_mode, b.dominant_mode)

    def test_policy_temperature_change_recalibrates_probabilities(self) -> None:
        norm, corr = self._build_wafer_inputs("W-TEMP", 448.0, 13.5, False)
        r1 = self.calibrator.calibrate_wafer(norm, corr, self.policy)
        v2 = self.store.publish_policy(
            expected_version=self.policy.version,
            patch={"calibration": {"temperature": 3.5, "intercept": -3.0}},
        )
        r2 = self.calibrator.calibrate_wafer(norm, corr, v2)
        self.assertNotAlmostEqual(r1.temp_scaled_prob, r2.temp_scaled_prob, places=3)


if __name__ == "__main__":
    unittest.main()
