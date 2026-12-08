"""Unit tests for blindspot_ipw_corrector."""

from __future__ import annotations

from pathlib import Path
import random
import tempfile
import unittest

from wafer_probe_stat.blindspot_ipw_corrector import (
    BlindspotIPWCorrector,
    compute_effective_sample_size,
    shrink_ring_failure_rate,
)
from wafer_probe_stat.die_stream_ingest import DieStreamIngestService
from wafer_probe_stat.fab_policy_wal import FabPolicyWalStore


class TestBlindspotIPWCorrector(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FabPolicyWalStore(Path(self._tmp.name) / "ipw.db")
        self.policy = self.store.get_active_policy()
        self.ingestor = DieStreamIngestService()
        self.corrector = BlindspotIPWCorrector()

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_edge_blindspot_ipw_debias_and_eb_shrinkage(self) -> None:
        # Center has 40 sampled dies (high propensity 0.92) all passing;
        # Edge has 8 sampled dies (low propensity 0.10) with 6 failures (75% edge fail).
        dies = []
        for i in range(40):
            dies.append(
                {"die_id": f"C-{i}", "ring": "center", "passed": True, "propensity": 0.92, "channels": {"vth": 420.0}}
            )
        for i in range(8):
            dies.append(
                {
                    "die_id": f"E-{i}",
                    "ring": "edge_bevel",
                    "passed": i < 2,
                    "propensity": 0.10,
                    "channels": {"vth": 445.0},
                }
            )
        batch = self.ingestor.ingest_wafer("LOT-IPW", "W-EDGE", dies, event_ts=100.0, record_in_buffer=False)
        corr = self.corrector.correct_wafer(batch, self.policy)

        # Raw yield overestimates heavily (42/48 = 0.875) because center dies dominate sample count;
        # IPW yield must drop substantially lower than raw yield!
        self.assertAlmostEqual(corr.raw_yield_est, 42.0 / 48.0, places=6)
        self.assertLess(corr.ipw_yield_est, corr.raw_yield_est - 0.25)
        self.assertGreater(corr.yield_bias_delta, 0.25)

        # Sparse 1-die edge failure must be shrunk toward baseline prior rather than collapsing to 1.0
        sparse_dies = dies[:40] + [
            {"die_id": "E-ONLY", "ring": "edge_bevel", "passed": False, "propensity": 0.10, "channels": {"vth": 445.0}}
        ]
        sparse_batch = self.ingestor.ingest_wafer("LOT-IPW", "W-SPARSE", sparse_dies, event_ts=110.0, record_in_buffer=False)
        sparse_corr = self.corrector.correct_wafer(sparse_batch, self.policy)
        edge_est = sparse_corr.ring_estimates["edge_bevel"]
        self.assertTrue(edge_est.is_sparse)
        self.assertEqual(edge_est.raw_fail_rate, 1.0)
        self.assertLess(edge_est.shrunk_fail_rate, 0.25)
        self.assertIn("EDGE_RING_SPARSE_SHRUNK", sparse_corr.reason_codes)

    def test_tiny_propensity_is_clipped_to_bound_variance(self) -> None:
        dies = [
            {"die_id": "C1", "ring": "center", "passed": True, "propensity": 0.95, "channels": {"vth": 420.0}},
            {"die_id": "E1", "ring": "edge_bevel", "passed": False, "propensity": 0.0001, "channels": {"vth": 440.0}},
        ]
        batch = self.ingestor.ingest_wafer("LOT-CLIP", "W1", dies, event_ts=100.0, record_in_buffer=False)
        corr = self.corrector.correct_wafer(batch, self.policy)
        edge = corr.ring_estimates["edge_bevel"]
        self.assertTrue(edge.propensity_clipped)
        self.assertLessEqual(edge.mean_ipw_weight, 25.0 + 1e-9)
        self.assertIn("IPW_WEIGHT_CAPPED", corr.reason_codes)

    def test_stuck_sensors_excluded_from_yield_while_missing_tracks_coverage(self) -> None:
        dies = [
            {"die_id": "C1", "ring": "center", "passed": True, "propensity": 0.9, "channels": {"vth": 420.0}},
            {"die_id": "C2", "ring": "center", "passed": True, "propensity": 0.9, "channels": {"vth": 421.0}},
            {"die_id": "S1", "ring": "center", "passed": False, "propensity": 0.9, "channels": {"vth": -9999.0}},
            {"die_id": "M1", "ring": "center", "passed": None, "propensity": 0.9, "channels": {"vth": "SKIP"}},
        ]
        batch = self.ingestor.ingest_wafer("LOT-ST", "W1", dies, event_ts=100.0, record_in_buffer=False)
        corr = self.corrector.correct_wafer(batch, self.policy)
        self.assertEqual(corr.total_decided_dies, 2)
        self.assertEqual(corr.total_stuck_dies, 1)
        self.assertEqual(corr.total_missing_dies, 1)
        self.assertAlmostEqual(corr.raw_yield_est, 1.0, places=9)
        self.assertIn("STUCK_SENSOR_FILTERED", corr.reason_codes)

    def test_empty_wafer_falls_back_cleanly_to_prior(self) -> None:
        batch = self.ingestor.ingest_wafer("LOT-E", "W-EMPTY", [], event_ts=100.0, record_in_buffer=False)
        corr = self.corrector.correct_wafer(batch, self.policy)
        self.assertEqual(corr.total_decided_dies, 0)
        self.assertEqual(corr.ring_coverage_ratio, 0.0)
        self.assertIn("NO_DECIDED_DIES_PRIOR_FALLBACK", corr.reason_codes)
        self.assertGreater(corr.eb_ipw_yield_est, 0.90)

    def test_order_invariance_and_kish_effective_sample_size(self) -> None:
        rng = random.Random(77)
        dies = [
            {
                "die_id": f"D-{i}",
                "ring": ("center", "mid_ring", "outer_ring", "edge_bevel")[i % 4],
                "passed": (i % 5 != 0),
                "propensity": (0.9, 0.7, 0.3, 0.12)[i % 4],
                "channels": {"vth": 420.0 + i},
            }
            for i in range(28)
        ]
        b1 = self.ingestor.ingest_wafer("LOT-O", "W1", dies, event_ts=100.0, record_in_buffer=False)
        shuffled = list(dies)
        rng.shuffle(shuffled)
        b2 = self.ingestor.ingest_wafer("LOT-O", "W1", shuffled, event_ts=100.0, record_in_buffer=False)
        c1 = self.corrector.correct_wafer(b1, self.policy)
        c2 = self.corrector.correct_wafer(b2, self.policy)
        self.assertAlmostEqual(c1.ipw_yield_est, c2.ipw_yield_est, places=12)
        self.assertAlmostEqual(c1.eb_ipw_yield_est, c2.eb_ipw_yield_est, places=12)
        self.assertAlmostEqual(compute_effective_sample_size([2.0, 2.0, 2.0, 2.0]), 4.0, places=9)
        self.assertLess(compute_effective_sample_size([1.0, 1.0, 1.0, 20.0]), 2.0)

    def test_shrinkage_monotonic_convergence_with_sample_size(self) -> None:
        r_small, w_small = shrink_ring_failure_rate(1, 2, prior_fail_rate=0.05, shrinkage_strength=20.0)
        r_large, w_large = shrink_ring_failure_rate(50, 100, prior_fail_rate=0.05, shrinkage_strength=20.0)
        self.assertLess(w_small, w_large)
        self.assertLess(r_small, r_large)
        self.assertGreater(r_large, 0.40)


if __name__ == "__main__":
    unittest.main()
