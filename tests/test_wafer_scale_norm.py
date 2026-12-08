"""Unit tests for wafer_scale_norm."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from wafer_probe_stat.die_stream_ingest import DieStreamIngestService
from wafer_probe_stat.fab_policy_wal import FabPolicyWalStore
from wafer_probe_stat.wafer_scale_norm import (
    WaferScaleNormalizer,
    robust_standardize_series,
)


class TestWaferScaleNorm(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FabPolicyWalStore(Path(self._tmp.name) / "norm.db")
        self.policy = self.store.get_active_policy()
        self.ingestor = DieStreamIngestService()
        self.normalizer = WaferScaleNormalizer()

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _sample_dies(self) -> list[dict]:
        return [
            {"die_id": "C1", "ring": "center", "passed": True, "channels": {"vth": 420.0, "iddq": 8.5, "rds": 42.0}},
            {"die_id": "C2", "ring": "center", "passed": True, "channels": {"vth": 434.0, "iddq": 10.1, "rds": 45.5}},
            {"die_id": "M1", "ring": "mid_ring", "passed": True, "channels": {"vth": 438.0, "iddq": 10.8, "rds": 46.8}},
            {"die_id": "E1", "ring": "edge_bevel", "passed": False, "channels": {"vth": 476.0, "iddq": 17.6, "rds": 58.0}},
        ]

    def test_heterogeneous_scale_and_shift_invariance(self) -> None:
        batch = self.ingestor.ingest_wafer("LOT-N1", "W1", self._sample_dies(), event_ts=100.0, record_in_buffer=False)
        report = self.normalizer.verify_affine_invariance(
            batch=batch,
            policy=self.policy,
            channel="vth_mv",
            scale_factor=100.0,
            shift_offset=5000.0,
        )
        self.assertTrue(report.is_invariant)
        self.assertLess(report.max_z_diff, 1e-6)
        self.assertLess(report.max_composite_diff, 1e-6)

        # Standalone robust series standardization is also shift/scale invariant
        raw = [10.0, 12.0, 13.0, 15.0, 18.0, 21.0]
        scaled = [x * 37.5 - 912.3 for x in raw]
        z1, const1 = robust_standardize_series(raw)
        z2, const2 = robust_standardize_series(scaled)
        self.assertFalse(const1)
        self.assertFalse(const2)
        for a, b in zip(z1, z2):
            self.assertAlmostEqual(a, b, places=9)

    def test_single_vs_mixed_batch_normalization_invariance(self) -> None:
        batch = self.ingestor.ingest_wafer("LOT-N2", "W1", self._sample_dies(), event_ts=100.0, record_in_buffer=False)
        batch_vecs = self.normalizer.normalize_batch(batch.dies, self.policy)
        single_vecs = [self.normalizer.normalize_die(d, self.policy) for d in batch.dies]
        self.assertEqual(len(batch_vecs), len(single_vecs))
        for bv, sv in zip(batch_vecs, single_vecs):
            self.assertEqual(bv.die_id, sv.die_id)
            self.assertAlmostEqual(bv.composite_score, sv.composite_score, places=12)
            self.assertAlmostEqual(bv.energy_distance, sv.energy_distance, places=12)
            for ch in bv.z_scores:
                self.assertAlmostEqual(bv.z_scores[ch], sv.z_scores[ch], places=12)

    def test_extreme_value_clipping_preserves_ood_energy_signal(self) -> None:
        extreme_die = [
            {
                "die_id": "EX1",
                "ring": "center",
                "passed": False,
                "channels": {"vth": 900.0, "iddq": 60.0, "rds": 200.0},
            }
        ]
        batch = self.ingestor.ingest_wafer("LOT-N3", "W-EX", extreme_die, event_ts=100.0, record_in_buffer=False)
        res = self.normalizer.normalize_wafer(batch, self.policy)
        vec = res.die_vectors[0]
        self.assertEqual(vec.z_scores["vth_mv"], 6.0)
        self.assertIn("vth_mv", vec.clipped_channels)
        self.assertGreater(vec.energy_distance, 6.0)
        self.assertGreater(res.wafer_max_raw_z, 10.0)

    def test_zero_scale_baseline_channel_guard_no_division_by_zero(self) -> None:
        updated = self.store.publish_policy(
            expected_version=self.policy.version,
            patch={"ring_specs": {"center": {"channel_baselines": {"rds_ohm": {"scale": 0.0}}}}},
        )
        dies = [{"die_id": "Z1", "ring": "center", "passed": True, "channels": {"vth": 420.0, "iddq": 8.5, "rds": 42.0}}]
        batch = self.ingestor.ingest_wafer("LOT-Z", "WZ", dies, event_ts=100.0, record_in_buffer=False)
        res = self.normalizer.normalize_wafer(batch, updated)
        self.assertIn("rds_ohm", res.constant_channels)
        self.assertEqual(res.die_vectors[0].z_scores["rds_ohm"], 0.0)
        self.assertTrue(math.isfinite(res.wafer_composite_score))

    def test_policy_version_change_invalidates_normalizer_cache(self) -> None:
        batch = self.ingestor.ingest_wafer("LOT-C", "WC", self._sample_dies(), event_ts=100.0, record_in_buffer=False)
        r1 = self.normalizer.normalize_wafer(batch, self.policy)
        r2 = self.normalizer.normalize_wafer(batch, self.policy)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        rebuilds_before = self.normalizer.cache_rebuild_count

        v2 = self.store.publish_policy(
            expected_version=self.policy.version,
            patch={"ring_specs": {"center": {"channel_baselines": {"vth_mv": {"center": 450.0}}}}},
        )
        r3 = self.normalizer.normalize_wafer(batch, v2)
        self.assertFalse(r3.cache_hit)
        self.assertEqual(self.normalizer.cache_rebuild_count, rebuilds_before + 1)
        self.assertNotAlmostEqual(
            r1.ring_summaries["center"].channel_mean_z["vth_mv"],
            r3.ring_summaries["center"].channel_mean_z["vth_mv"],
            places=3,
        )

    def test_constant_standalone_series_returns_zeros(self) -> None:
        zs, is_const = robust_standardize_series([5.0, 5.0, 5.0, 5.0])
        self.assertTrue(is_const)
        self.assertEqual(zs, [0.0, 0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
