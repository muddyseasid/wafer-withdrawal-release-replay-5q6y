"""Unit tests for lot_drift_sentinel."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from wafer_probe_stat.blindspot_ipw_corrector import BlindspotIPWCorrector
from wafer_probe_stat.die_stream_ingest import DieStreamIngestService
from wafer_probe_stat.fab_policy_wal import FabPolicyWalStore
from wafer_probe_stat.lot_drift_sentinel import (
    DriftLevel,
    LotDriftSentinel,
    aligned_site_profile_divergence,
    compute_safe_js_divergence,
    compute_safe_psi,
)
from wafer_probe_stat.wafer_scale_norm import WaferScaleNormalizer
from wafer_probe_stat.yield_logit_calibrator import YieldLogitCalibrator


class TestLotDriftSentinel(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FabPolicyWalStore(Path(self._tmp.name) / "drift.db")
        self.policy = self.store.get_active_policy()
        self.ingestor = DieStreamIngestService()
        self.normalizer = WaferScaleNormalizer()
        self.corrector = BlindspotIPWCorrector()
        self.calibrator = YieldLogitCalibrator()
        self.sentinel = LotDriftSentinel(policy_store=self.store)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _observe(self, lot_id: str, wafer_id: str, event_ts: float, fail_rate_target: float, site_head: str = "HEAD_0", policy=None):
        pol = policy or self.policy
        dies = []
        for ring, count in (("center", 12), ("mid_ring", 10), ("outer_ring", 10), ("edge_bevel", 10)):
            fail_n = int(round(count * fail_rate_target))
            for i in range(count):
                dies.append(
                    {
                        "die_id": f"{wafer_id}-{ring}-{i}",
                        "ring": ring,
                        "passed": i >= fail_n,
                        "site_head_id": site_head,
                        "channels": {"vth": 425.0 + fail_rate_target * 20.0, "iddq": 9.0, "rds": 43.0},
                    }
                )
        batch = self.ingestor.ingest_wafer(lot_id, wafer_id, dies, event_ts=event_ts, site_head_id=site_head)
        norm = self.normalizer.normalize_wafer(batch, pol)
        corr = self.corrector.correct_wafer(batch, pol)
        calib = self.calibrator.calibrate_wafer(norm, corr, pol)
        return self.sentinel.observe_wafer(lot_id, wafer_id, event_ts, site_head, norm, corr, calib, pol)

    def test_empty_window_and_all_pass_all_fail_degenerate_buckets(self) -> None:
        empty = self.sentinel.evaluate_as_of("LOT-NONE", as_of_ts=1000.0, policy=self.policy)
        self.assertEqual(empty.drift_level, DriftLevel.EMPTY_WINDOW)
        self.assertEqual(empty.window_size, 0)
        self.assertIn("EMPTY_DRIFT_WINDOW", empty.degenerate_flags)

        all_pass = self._observe("LOT-AP", "W-AP", 1000.0, fail_rate_target=0.0)
        self.assertIn("ALL_PASS_DEGENERATE", all_pass.degenerate_flags)
        self.assertTrue(math.isfinite(all_pass.psi_score))
        self.assertTrue(math.isfinite(all_pass.js_divergence))

        all_fail = self._observe("LOT-AF", "W-AF", 1000.0, fail_rate_target=1.0)
        self.assertIn("ALL_FAIL_DEGENERATE", all_fail.degenerate_flags)
        self.assertEqual(all_fail.drift_level, DriftLevel.ALERT)
        self.assertTrue(math.isfinite(all_fail.psi_score))

    def test_causal_window_no_future_leakage_and_withdrawal(self) -> None:
        # First observe two healthy wafers at t=100, t=200
        self._observe("LOT-C", "W1", 100.0, fail_rate_target=0.0)
        r_t200_before = self._observe("LOT-C", "W2", 200.0, fail_rate_target=0.0)
        self.assertEqual(r_t200_before.drift_level, DriftLevel.STABLE)

        # Observe catastrophic drift wafers in the future at t=500, t=600
        self._observe("LOT-C", "W3", 500.0, fail_rate_target=0.9)
        r_t600 = self._observe("LOT-C", "W4", 600.0, fail_rate_target=0.9)
        self.assertEqual(r_t600.drift_level, DriftLevel.ALERT)

        # Re-evaluating causally at t=200 must NEVER leak W3/W4 from the future
        r_t200_after = self.sentinel.evaluate_as_of("LOT-C", as_of_ts=200.0, policy=self.policy)
        self.assertEqual(r_t200_after.included_wafer_ids, ("W1", "W2"))
        self.assertAlmostEqual(r_t200_after.psi_score, r_t200_before.psi_score, places=12)
        self.assertEqual(r_t200_after.drift_level, DriftLevel.STABLE)

        # Withdrawing W3 and W4 restores stable lot state
        removed3, _ = self.sentinel.retract_wafer("LOT-C", "W3", self.policy)
        removed4, after_wd = self.sentinel.retract_wafer("LOT-C", "W4", self.policy)
        self.assertTrue(removed3 and removed4)
        self.assertEqual(after_wd.drift_level, DriftLevel.STABLE)
        self.assertEqual(after_wd.consecutive_alerts, 0)
        self.assertEqual(after_wd.included_wafer_ids, ("W1", "W2"))

    def test_policy_version_switch_clears_stale_drift_state(self) -> None:
        self._observe("LOT-V", "W1", 100.0, fail_rate_target=0.9)
        r1 = self._observe("LOT-V", "W2", 200.0, fail_rate_target=0.9)
        self.assertEqual(r1.consecutive_alerts, 2)

        v2 = self.store.publish_policy(
            expected_version=self.policy.version,
            patch={"drift": {"warn_psi": 0.18, "alert_psi": 0.30}},
        )
        # Observing under v2 must discard old v1 drift history and start clean
        r2 = self._observe("LOT-V", "W3", 300.0, fail_rate_target=0.0, policy=v2)
        self.assertEqual(r2.policy_version, v2.version)
        self.assertEqual(r2.included_wafer_ids, ("W3",))
        self.assertEqual(r2.drift_level, DriftLevel.STABLE)
        self.assertGreaterEqual(self.sentinel.stale_purge_count, 1)

    def test_checkpoint_persists_and_reloads_across_sentinel_restart(self) -> None:
        self._observe("LOT-R", "W1", 100.0, fail_rate_target=0.05)
        self._observe("LOT-R", "W2", 200.0, fail_rate_target=0.05)

        fresh_sentinel = LotDriftSentinel(policy_store=self.store)
        reloaded = fresh_sentinel.evaluate_as_of("LOT-R", as_of_ts=250.0, policy=self.policy)
        self.assertEqual(reloaded.included_wafer_ids, ("W1", "W2"))
        self.assertEqual(reloaded.window_size, 2)

    def test_multi_site_profile_divergence_is_permutation_invariant(self) -> None:
        base = {
            "HEAD_0": [0.02, 0.03, 0.05, 0.10],
            "HEAD_1": [0.01, 0.02, 0.04, 0.25],
        }
        curr_same_order = {
            "HEAD_0": [0.02, 0.03, 0.05, 0.11],
            "HEAD_1": [0.01, 0.02, 0.04, 0.26],
        }
        curr_swapped_labels = {
            "HEAD_A": [0.01, 0.02, 0.04, 0.26],
            "HEAD_B": [0.02, 0.03, 0.05, 0.11],
        }
        d1 = aligned_site_profile_divergence(base, curr_same_order)
        d2 = aligned_site_profile_divergence(base, curr_swapped_labels)
        self.assertAlmostEqual(d1, d2, places=12)

    def test_safe_psi_and_js_handle_zero_bins_cleanly(self) -> None:
        psi = compute_safe_psi([0.0, 0.0, 1.0], [0.0, 0.5, 0.5])
        js = compute_safe_js_divergence([0.0, 0.0, 1.0], [0.0, 0.5, 0.5])
        self.assertTrue(math.isfinite(psi) and psi >= 0.0)
        self.assertTrue(math.isfinite(js) and js >= 0.0)
        self.assertAlmostEqual(compute_safe_psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]), 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
