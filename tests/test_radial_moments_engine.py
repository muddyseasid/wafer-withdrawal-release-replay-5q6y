"""Unit tests for radial_moments_engine."""

from __future__ import annotations

from decimal import Decimal
import math
import random
import unittest

from wafer_probe_stat.die_stream_ingest import DieStreamIngestService
from wafer_probe_stat.radial_moments_engine import (
    RadialMomentsEngine,
    RunningCovarianceAccumulator,
    RunningMomentAccumulator,
    align_cluster_labels,
    merge_bivariate_moments,
    merge_channel_moments,
)


class TestRadialMomentsEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = DieStreamIngestService()
        self.engine = RadialMomentsEngine()

    def test_large_offset_variance_stability_and_zero_variance_guard(self) -> None:
        offset = Decimal("1000000000")
        deltas = [Decimal(x) for x in ("0.10", "-0.25", "0.40", "0.05", "-0.30", "0.18", "-0.12", "0.22")]
        exact_vals = [offset + d for d in deltas]
        exact_mean = sum(exact_vals) / Decimal(len(exact_vals))
        exact_var = sum((x - exact_mean) ** 2 for x in exact_vals) / Decimal(len(exact_vals) - 1)

        acc = RunningMomentAccumulator("vth_mv")
        acc.update_many(float(x) for x in exact_vals)
        snap = acc.snapshot()

        self.assertTrue(math.isfinite(snap.sample_variance))
        self.assertGreaterEqual(snap.sample_variance, 0.0)
        self.assertAlmostEqual(snap.sample_variance, float(exact_var), places=7)
        self.assertAlmostEqual(snap.mean, float(exact_mean), places=6)

        # Constant channel guard: zero variance must never divide by zero or yield NaN
        const_acc = RunningMomentAccumulator("iddq_ua")
        const_acc.update_many([12.5] * 20)
        const_snap = const_acc.snapshot()
        self.assertTrue(const_snap.is_constant())
        self.assertEqual(const_snap.sample_variance, 0.0)
        self.assertGreater(const_snap.safe_std(eps=1e-9), 0.0)
        self.assertTrue(math.isfinite(const_snap.safe_std(eps=1e-9)))

    def test_chunk_batch_equivalence_with_single_pass(self) -> None:
        rng = random.Random(101)
        dies = [
            {
                "die_id": f"D-{i}",
                "x": i % 8,
                "y": i // 8,
                "ring": ("center", "mid_ring", "outer_ring", "edge_bevel")[i % 4],
                "passed": (i % 7 != 0),
                "channels": {
                    "vth": 1e9 + rng.uniform(-1.5, 1.5),
                    "iddq": 8.0 + rng.uniform(-1.0, 1.0),
                    "rds": 40.0 + rng.uniform(-2.0, 2.0),
                },
            }
            for i in range(60)
        ]
        full_batch = self.ingestor.ingest_wafer("LOT-M", "W-FULL", dies, event_ts=100.0, record_in_buffer=False)
        full_report = self.engine.summarize_wafer(full_batch)

        # Split into irregular chunks (3, 7, 11, 19, 20) and merge reports
        cuts = [0, 3, 10, 21, 40, 60]
        part_reports = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            part_batch = self.ingestor.ingest_wafer("LOT-M", "W-FULL", dies[a:b], event_ts=100.0, record_in_buffer=False)
            part_reports.append(self.engine.summarize_wafer(part_batch))
        merged = self.engine.merge_reports(part_reports)

        for ch in ("vth_mv", "iddq_ua", "rds_ohm"):
            self.assertAlmostEqual(
                full_report.overall_channels[ch].mean,
                merged.overall_channels[ch].mean,
                places=7,
            )
            self.assertAlmostEqual(
                full_report.overall_channels[ch].sample_variance,
                merged.overall_channels[ch].sample_variance,
                places=7,
            )

    def test_permutation_invariance_and_cluster_label_alignment(self) -> None:
        rng = random.Random(202)
        values = [1e9 + rng.uniform(-3.0, 3.0) for _ in range(45)]
        acc1 = RunningMomentAccumulator("vth_mv")
        acc1.update_many(values)
        s1 = acc1.snapshot()

        permuted = list(values)
        rng.shuffle(permuted)
        acc2 = RunningMomentAccumulator("vth_mv")
        acc2.update_many(permuted)
        s2 = acc2.snapshot()
        self.assertAlmostEqual(s1.mean, s2.mean, places=7)
        self.assertAlmostEqual(s1.sample_variance, s2.sample_variance, places=7)

        # Cluster label permutation invariance: swapping 0->2, 1->0, 2->1 must still score 1.0
        ref = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
        remapped = [{0: 2, 1: 3, 2: 0, 3: 1}[x] for x in ref]
        aligned = align_cluster_labels(ref, remapped)
        self.assertAlmostEqual(aligned.accuracy, 1.0, places=9)
        self.assertEqual(aligned.matched_count, len(ref))

    def test_bivariate_covariance_and_parallel_merge(self) -> None:
        xs = [1e6 + i * 0.5 for i in range(30)]
        ys = [2.0 * (x - 1e6) + 5.0 for x in xs]
        full = RunningCovarianceAccumulator("vth_mv", "iddq_ua")
        for x, y in zip(xs, ys):
            full.update(x, y)
        s_full = full.snapshot()

        left = RunningCovarianceAccumulator("vth_mv", "iddq_ua")
        right = RunningCovarianceAccumulator("vth_mv", "iddq_ua")
        for x, y in zip(xs[:11], ys[:11]):
            left.update(x, y)
        for x, y in zip(xs[11:], ys[11:]):
            right.update(x, y)
        s_merged = merge_bivariate_moments(left.snapshot(), right.snapshot())

        self.assertAlmostEqual(s_full.sample_covariance, s_merged.sample_covariance, places=8)
        self.assertAlmostEqual(s_full.pearson_r, 1.0, places=9)
        self.assertAlmostEqual(s_merged.pearson_r, 1.0, places=9)

    def test_bivariate_degenerate_constant_channel_returns_zero_correlation(self) -> None:
        cov = RunningCovarianceAccumulator("vth_mv", "rds_ohm")
        for i in range(10):
            cov.update(420.0 + i, 42.0)
        snap = cov.snapshot()
        self.assertTrue(snap.is_degenerate)
        self.assertEqual(snap.pearson_r, 0.0)
        self.assertEqual(snap.sample_covariance, 0.0)

    def test_stuck_and_missing_dies_excluded_from_moments(self) -> None:
        dies = [
            {"die_id": "D1", "ring": "center", "passed": True, "channels": {"vth": 420.0, "iddq": 8.0, "rds": 40.0}},
            {"die_id": "D2", "ring": "center", "passed": True, "channels": {"vth": 430.0, "iddq": 9.0, "rds": 44.0}},
            {"die_id": "D3", "ring": "center", "passed": False, "channels": {"vth": -9999.0, "iddq": 8.0, "rds": 42.0}},
            {"die_id": "D4", "ring": "center", "passed": None, "channels": {"vth": "SKIP", "iddq": None, "rds": "-"}},
        ]
        batch = self.ingestor.ingest_wafer("LOT-S", "W1", dies, event_ts=50.0, record_in_buffer=False)
        report = self.engine.summarize_wafer(batch)
        center = report.ring_summaries["center"]
        self.assertEqual(center.observed_dies, 2)
        self.assertEqual(center.stuck_dies, 1)
        self.assertEqual(center.missing_dies, 1)
        self.assertAlmostEqual(center.channel_moments["vth_mv"].mean, 425.0, places=9)
        # Merging with empty accumulator preserves exact moments
        empty = RunningMomentAccumulator("vth_mv").snapshot()
        self.assertEqual(merge_channel_moments(empty, center.channel_moments["vth_mv"]).mean, 425.0)


if __name__ == "__main__":
    unittest.main()
