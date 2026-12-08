"""Unit tests for die_stream_ingest."""

from __future__ import annotations

import math
import unittest

from wafer_probe_stat.die_stream_ingest import (
    DieGridView,
    DieStreamIngestService,
    SignalAvailability,
    classify_and_convert_reading,
    classify_ring,
    parse_utc_timestamp,
)


class TestDieStreamIngest(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = DieStreamIngestService(max_lateness_sec=300.0)

    def test_three_state_missingness_distinguishes_zero_missing_and_stuck(self) -> None:
        r_zero = classify_and_convert_reading("iddq_ua", 0.0, "uA")
        r_miss_none = classify_and_convert_reading("iddq_ua", None, "uA")
        r_miss_skip = classify_and_convert_reading("iddq_ua", "SKIP", "uA")
        r_stuck_rail = classify_and_convert_reading("iddq_ua", -9999.0, "uA")
        r_stuck_nan = classify_and_convert_reading("iddq_ua", float("nan"), "uA")
        r_stuck_pin = classify_and_convert_reading("iddq_ua", 8.5, "uA", pin_status="OPEN_PIN")

        self.assertEqual(r_zero.availability, SignalAvailability.OBSERVED)
        self.assertEqual(r_zero.value, 0.0)
        self.assertEqual(r_miss_none.availability, SignalAvailability.MISSING_NOT_MEASURED)
        self.assertEqual(r_miss_skip.availability, SignalAvailability.MISSING_NOT_MEASURED)
        self.assertEqual(r_stuck_rail.availability, SignalAvailability.SENSOR_STUCK_SENTINEL)
        self.assertEqual(r_stuck_nan.availability, SignalAvailability.SENSOR_STUCK_SENTINEL)
        self.assertEqual(r_stuck_pin.availability, SignalAvailability.SENSOR_STUCK_SENTINEL)

    def test_heterogeneous_unit_conversions_match_canonical_scale(self) -> None:
        v_volts = classify_and_convert_reading("vth_mv", 0.425, "V")
        v_mv = classify_and_convert_reading("vth_mv", 425.0, "mV")
        v_uv = classify_and_convert_reading("vth_mv", 425000.0, "uV")
        self.assertAlmostEqual(v_volts.value, 425.0, places=9)
        self.assertAlmostEqual(v_mv.value, 425.0, places=9)
        self.assertAlmostEqual(v_uv.value, 425.0, places=9)

        i_ma = classify_and_convert_reading("iddq_ua", 0.012, "mA")
        i_na = classify_and_convert_reading("iddq_ua", 12000.0, "nA")
        self.assertAlmostEqual(i_ma.value, 12.0, places=9)
        self.assertAlmostEqual(i_na.value, 12.0, places=9)

        r_kohm = classify_and_convert_reading("rds_ohm", 0.045, "kohm")
        r_mohm = classify_and_convert_reading("rds_ohm", 45000.0, "mohm")
        self.assertAlmostEqual(r_kohm.value, 45.0, places=9)
        self.assertAlmostEqual(r_mohm.value, 45.0, places=9)

    def test_timezone_offset_normalization_aligns_utc_instant(self) -> None:
        ts_z = parse_utc_timestamp("2026-12-08T00:30:00Z")
        ts_plus8 = parse_utc_timestamp("2026-12-08T08:30:00+08:00")
        ts_minus5 = parse_utc_timestamp("2026-12-07T19:30:00-05:00")
        self.assertAlmostEqual(ts_z, ts_plus8, places=6)
        self.assertAlmostEqual(ts_z, ts_minus5, places=6)

    def test_transposed_strided_wafer_map_and_causal_cutoff(self) -> None:
        rows, cols = 4, 5
        contiguous = []
        for r in range(rows):
            for c in range(cols):
                contiguous.append(
                    {
                        "passed": (r + c) % 3 != 0,
                        "channels": {"vth": 415.0 + r * 4.0 + c * 1.5, "iddq": 8.0 + c * 0.3, "rds": 40.0 + r},
                    }
                )
        row_view = DieGridView(contiguous, rows=rows, cols=cols, row_stride=cols, col_stride=1, offset=0)

        # Build column-major transposed storage with leading sentinel padding and stride=2
        pad_prefix = [{"channels": {"vth": -9999.0}}] * 3
        transposed_flat = []
        for c in range(cols):
            for r in range(rows):
                transposed_flat.append(contiguous[r * cols + c])
                transposed_flat.append({"channels": {"vth": -9999.0}})  # interleaved gap
        strided_buf = pad_prefix + transposed_flat
        strided_view = DieGridView(
            strided_buf,
            rows=rows,
            cols=cols,
            row_stride=2,
            col_stride=rows * 2,
            offset=3,
        )

        b_contig = self.svc.ingest_grid_view("LOT-G1", "W1", row_view, "2026-12-08T01:00:00Z")
        b_stride = self.svc.ingest_grid_view("LOT-G1", "W2", strided_view, "2026-12-08T01:05:00Z")
        self.assertEqual(len(b_contig.dies), len(b_stride.dies))
        for d1, d2 in zip(b_contig.dies, b_stride.dies):
            self.assertEqual((d1.x, d1.y, d1.ring, d1.passed), (d2.x, d2.y, d2.ring, d2.passed))
            self.assertAlmostEqual(d1.observed_value("vth_mv"), d2.observed_value("vth_mv"), places=9)

        # Causal slice at 01:02:00Z must include W1 and strictly exclude future wafer W2
        slice_early = self.svc.causal_slice("LOT-G1", "2026-12-08T01:02:00Z")
        self.assertEqual([b.wafer_id for b in slice_early], ["W1"])

    def test_late_wafer_flagging_and_withdrawal_notice(self) -> None:
        die = [{"die_id": "D1", "x": 0, "y": 0, "ring": "center", "passed": True, "channels": {"vth": 420.0}}]
        b1 = self.svc.ingest_wafer("LOT-L1", "W-10", die, event_ts=2000.0, arrival_ts=2005.0)
        b2 = self.svc.ingest_wafer("LOT-L1", "W-20", die, event_ts=3000.0, arrival_ts=3005.0)
        # Watermark is now 3000 - 300 = 2700; event_ts=2100 is late
        b_late = self.svc.ingest_wafer("LOT-L1", "W-15", die, event_ts=2100.0, arrival_ts=3050.0)
        self.assertFalse(b1.is_late)
        self.assertFalse(b2.is_late)
        self.assertTrue(b_late.is_late)

        ordered = self.svc.causal_slice("LOT-L1", as_of_ts=3500.0)
        self.assertEqual([b.wafer_id for b in ordered], ["W-10", "W-15", "W-20"])

        notice = self.svc.withdraw_wafer("LOT-L1", "W-15")
        self.assertTrue(notice.found)
        self.assertEqual(notice.withdrawn_event_ts, 2100.0)
        self.assertEqual(notice.affected_wafer_ids, ("W-20",))
        after = self.svc.causal_slice("LOT-L1", as_of_ts=3500.0)
        self.assertEqual([b.wafer_id for b in after], ["W-10", "W-20"])

    def test_order_independent_payload_digest_and_ring_classifier(self) -> None:
        dies = [
            {"die_id": "D1", "x": 0, "y": 0, "passed": True, "channels": {"vth": 420.0, "iddq": 8.0, "rds": 42.0}},
            {"die_id": "D2", "x": 6, "y": 0, "passed": True, "channels": {"vth": 425.0, "iddq": 9.0, "rds": 43.0}},
            {"die_id": "D3", "x": 9, "y": 3, "passed": False, "channels": {"vth": 440.0, "iddq": 12.0, "rds": 48.0}},
        ]
        b_fwd = self.svc.ingest_wafer("LOT-D", "W1", dies, event_ts=1000.0, record_in_buffer=False)
        b_rev = self.svc.ingest_wafer("LOT-D", "W1", list(reversed(dies)), event_ts=1000.0, record_in_buffer=False)
        self.assertEqual(b_fwd.payload_digest, b_rev.payload_digest)
        self.assertEqual(classify_ring(None, 0, 0, wafer_radius=10.0), "center")
        self.assertEqual(classify_ring(None, 6, 0, wafer_radius=10.0), "mid_ring")
        self.assertEqual(classify_ring(None, 8, 0, wafer_radius=10.0), "outer_ring")
        self.assertEqual(classify_ring(None, 10, 0, wafer_radius=10.0), "edge_bevel")
        self.assertTrue(math.isfinite(b_fwd.event_ts))


if __name__ == "__main__":
    unittest.main()
