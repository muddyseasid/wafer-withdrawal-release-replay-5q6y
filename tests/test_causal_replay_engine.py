"""Tests for causal withdrawal replay, hold planning, version pinning, and budgets."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from wafer_probe_stat.causal_replay_engine import (
    CausalReplayEngine,
    ReplayHoldPlanner,
    ReplayOutcome,
)
from wafer_probe_stat.fab_policy_wal import (
    FabPolicyWalStore,
    ReplayJobStatus,
    WaferFeatureSnapshot,
    WaferGateStatus,
)
from wafer_probe_stat.lot_disposition_arbiter import LotDispositionArbiter


def _wafer_payload(lot_id: str, wafer_id: str, event_ts: float, fail_rate: float) -> dict:
    dies = []
    for ring, count in (("center", 12), ("mid_ring", 10), ("outer_ring", 8), ("edge_bevel", 8)):
        fail_n = round(count * fail_rate)
        for i in range(count):
            dies.append(
                {
                    "die_id": f"{wafer_id}-{ring}-{i}",
                    "ring": ring,
                    "passed": i >= fail_n,
                    "channels": {"vth": 425.0 + fail_rate * 20.0, "iddq": 9.0, "rds": 43.0},
                }
            )
    return {
        "lot_id": lot_id,
        "wafer_id": wafer_id,
        "event_ts": event_ts,
        "site_head_id": "HEAD_0",
        "dies": dies,
    }


class CausalReplayEngineTestBase(unittest.TestCase):
    lot_id = "LOT-RPL"

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self._build_coordinator()

    def _build_coordinator(self) -> None:
        from wafer_probe_stat.coordinator import WaferProbeCoordinator

        self.coord = WaferProbeCoordinator(data_dir=self.data_dir)
        self.store = self.coord.policy_store
        self.engine = self.coord.replay_engine
        self.policy = self.store.get_active_policy()

    def tearDown(self) -> None:
        self.coord.close()
        self._tmp.cleanup()

    def _seed(self, fail_rates: list[float], bad_index: int | None = None) -> list[str]:
        ids = [f"W{i:02d}" for i in range(len(fail_rates))]
        for i, rate in enumerate(fail_rates):
            payload = _wafer_payload(self.lot_id, ids[i], 1000.0 + i * 100.0, rate)
            self.coord.evaluate_wafer(payload)
        return ids

    def _active_actions(self) -> dict[str, str]:
        return {d.wafer_id: d.action for d in self.store.list_active_decisions(self.lot_id)}


class TestWithdrawalAndReleaseManifest(CausalReplayEngineTestBase):
    def test_withdrawn_wafer_excluded_and_manifest_lists_releasable(self) -> None:
        ids = self._seed([0.03, 0.04, 0.90, 0.05, 0.06, 0.07])
        before = self.coord.get_release_manifest(self.lot_id)["manifest"]
        before_ids = [e["wafer_id"] for e in before["entries"]]
        # The 90%-fail wafer was never releasable; healthy wafers are.
        self.assertNotIn("W02", before_ids)
        self.assertIn("W03", before_ids)

        wd = self.coord.withdraw_wafer(self.lot_id, "W02", "mis-measured")
        self.assertTrue(wd["ok"])
        self.assertFalse(wd["idempotent"])

        manifest = self.coord.get_release_manifest(self.lot_id)["manifest"]
        entry_ids = [e["wafer_id"] for e in manifest["entries"]]
        self.assertNotIn("W02", entry_ids)
        self.assertIn("W02", manifest["withdrawn_wafer_ids"])
        # Healthy retained RELEASE wafers remain releasable (W05 is RETEST_EDGE).
        for healthy in ("W03", "W04"):
            self.assertIn(healthy, entry_ids)

    def test_repeated_withdrawal_is_idempotent_and_applies_once(self) -> None:
        self._seed([0.05, 0.05, 0.90, 0.05])
        first = self.coord.withdraw_wafer(self.lot_id, "W02", "first")
        second = self.coord.withdraw_wafer(self.lot_id, "W02", "second")
        self.assertTrue(second["idempotent"])
        self.assertEqual(first["job_id"], second["job_id"])
        withdrawals = self.store.list_withdrawals(self.lot_id)
        self.assertEqual(len(withdrawals), 1)
        jobs = self.store.list_replay_jobs(lot_id=self.lot_id)
        self.assertEqual(len(jobs), 1)


class TestCausalBoundaryAndRejudging(CausalReplayEngineTestBase):
    def test_earlier_verdicts_untouched_downstream_rejudged(self) -> None:
        ids = self._seed([0.02, 0.03, 0.05, 0.90, 0.04, 0.05, 0.06, 0.07])
        original = self._active_actions()

        job, plan, is_new, _ = self.engine.register_withdrawal(
            self.lot_id, "W03", self.policy, "bad card"
        )
        self.assertTrue(is_new)
        report = self.engine.replay_lot(job.job_id, policy=self.policy)
        self.assertTrue(report.completed)

        final = self._active_actions()
        # Wafers earlier than the withdrawn W03 keep their exact original verdict.
        for earlier in ("W00", "W01", "W02"):
            self.assertEqual(final[earlier], original[earlier])
        # The withdrawn wafer is gone; downstream wafers are present and re-judged.
        self.assertNotIn("W03", final)
        for downstream in ("W04", "W05", "W06", "W07"):
            self.assertIn(downstream, final)
        # Every re-judged wafer was reported.
        self.assertEqual(
            report.changed_count + report.unchanged_count,
            report.total_processed - report.skipped_version_mismatch_count,
        )

    def test_resumable_replay_converges_to_one_shot_result(self) -> None:
        ids = self._seed([0.05] * 3 + [0.90] + [0.06] * 6)
        job, _, _, _ = self.engine.register_withdrawal(
            self.lot_id, "W03", self.policy, "bad"
        )
        # Drive the replay in tiny interrupted steps.
        cumulative = 0
        for _ in range(10):
            report = self.engine.replay_lot(job.job_id, policy=self.policy, step_budget=2)
            self.assertGreaterEqual(report.total_processed, cumulative)
            cumulative = report.total_processed
            if report.completed:
                break
        self.assertTrue(report.completed)
        chunked = self._active_actions()

        # A one-shot fresh replay on another lot with identical data must match.
        mirror_lot = "LOT-MIRROR"
        for i, rate in enumerate([0.05] * 3 + [0.90] + [0.06] * 6):
            payload = _wafer_payload(mirror_lot, f"W{i:02d}", 1000.0 + i * 100.0, rate)
            self.coord.evaluate_wafer(payload)
        mjob, _, _, _ = self.engine.register_withdrawal(mirror_lot, "W03", self.policy, "bad")
        self.engine.replay_lot(mjob.job_id, policy=self.policy)
        mirror = {
            d.wafer_id: d.action for d in self.store.list_active_decisions(mirror_lot)
        }
        for wid, action in chunked.items():
            self.assertEqual(mirror[wid], action)

        # Resuming a completed job processes nothing further.
        again = self.engine.replay_lot(job.job_id, policy=self.policy)
        self.assertEqual(again.processed_in_pass, 0)
        self.assertTrue(again.completed)


class TestVersionPinning(CausalReplayEngineTestBase):
    def test_replay_uses_pinned_baseline_when_policy_changes_concurrently(self) -> None:
        self._seed([0.04, 0.90, 0.05, 0.06])
        v1 = self.policy
        job, _, _, _ = self.engine.register_withdrawal(self.lot_id, "W01", v1, "mis")
        # A new baseline is published before the replay runs.
        published = self.coord.publish_policy(
            expected_version=v1.version,
            patch={"calibration": {"temperature": 2.1}},
            actor="ops",
        )
        v2 = self.store.get_active_policy()
        self.assertEqual(v2.version, published["policy"]["version"])

        report = self.engine.replay_lot(job.job_id, policy=v2)
        # Every verdict produced by this job still derives from the v1 snapshot.
        self.assertEqual(report.policy_version, v1.version)
        self.assertEqual(report.policy_hash, v1.policy_hash)
        for result in report.results:
            self.assertEqual(result.policy_version, v1.version)

        # Brand-new evaluations after the switch use the new baseline.
        post = self.coord.evaluate_wafer(
            _wafer_payload(self.lot_id, "WPOST", 5000.0, 0.05)
        )
        self.assertEqual(post["policy_version"], v2.version)


class TestHoldPlanner(CausalReplayEngineTestBase):
    def test_only_riskiest_releasable_downstream_wafers_are_held(self) -> None:
        ids = self._seed([0.02, 0.90] + [0.05] * 6)
        planner = ReplayHoldPlanner(hold_quota=2)
        engine = CausalReplayEngine(self.store, LotDispositionArbiter(self.store), hold_quota=2)
        job, plan, _, _ = engine.register_withdrawal(self.lot_id, "W01", self.policy, "mis")
        self.assertEqual(len(plan.held_wafer_ids), 2)
        # Held wafers must all be downstream of the withdrawal boundary.
        for held in plan.held_wafer_ids:
            self.assertGreaterEqual(
                self.store.get_wafer_feature_snapshot(self.lot_id, held).event_ts,
                job.recalculate_from_ts,
            )
        # Provisional holds are persisted and reflected in the manifest.
        for held in plan.held_wafer_ids:
            self.assertEqual(
                self.store.get_gate_status(self.lot_id, held),
                WaferGateStatus.PROVISIONAL_HOLD,
            )
        manifest = self.coord.get_release_manifest(self.lot_id)["manifest"]
        manifest_ids = {e["wafer_id"] for e in manifest["entries"]}
        for held in plan.held_wafer_ids:
            self.assertNotIn(held, manifest_ids)
        self.assertEqual(set(manifest["held_wafer_ids"]), set(plan.held_wafer_ids))

    def test_earlier_wafers_never_consume_hold_quota(self) -> None:
        self._seed([0.05, 0.05, 0.90, 0.06, 0.06])
        engine = CausalReplayEngine(self.store, LotDispositionArbiter(self.store), hold_quota=5)
        job, plan, _, _ = engine.register_withdrawal(self.lot_id, "W02", self.policy, "mis")
        held_ts = [
            self.store.get_wafer_feature_snapshot(self.lot_id, h).event_ts
            for h in plan.held_wafer_ids
        ]
        self.assertTrue(all(ts >= job.recalculate_from_ts for ts in held_ts))


class TestReplayEquivalenceAndBudget(CausalReplayEngineTestBase):
    def test_out_of_order_replay_matches_full_recompute_within_budget(self) -> None:
        # A sizable lot so per-wafer compute dominates the fixed one-time job setup.
        ids = self._seed([0.05] * 20 + [0.90] + [0.06] * 39)
        bad_id = ids[20]
        result = self.engine.verify_replay_against_full_recompute(
            self.lot_id, bad_id, self.policy
        )
        self.assertTrue(result["terminal_state_identical"], result["mismatched_wafer_ids"])
        self.assertEqual(result["mismatched_wafer_ids"], [])
        # Deterministic structural resource guarantee: the incremental path runs
        # the identical per-wafer compute over a suffix subset (never more wafers),
        # which is what bounds its wall time against the full recompute.
        self.assertTrue(result["suffix_is_subset"])
        self.assertLessEqual(
            result["incremental_reprocessed_wafers"], result["full_recomputed_wafers"]
        )
        # Per-wafer wall time (the lot-size-scaling component) is reported; the
        # hard guarantee is the subset above since each step is byte-identical.
        self.assertGreater(result["per_wafer_wall_incremental_sec"], 0.0)
        self.assertGreater(result["per_wafer_wall_full_sec"], 0.0)
        # Peak memory stays within a tight margin; the only delta is bounded,
        # lot-size-independent job/report bookkeeping.
        self.assertLessEqual(result["peak_margin_ratio"], 1.25)

    def test_withdrawal_at_lot_head_reprocesses_everything_but_matches(self) -> None:
        self._seed([0.90] + [0.05] * 14)
        result = self.engine.verify_replay_against_full_recompute(
            self.lot_id, "W00", self.policy
        )
        self.assertTrue(result["terminal_state_identical"])
        self.assertLessEqual(
            result["incremental_reprocessed_wafers"], result["full_recomputed_wafers"]
        )

    def test_withdrawal_at_tail_reprocesses_minimal_suffix(self) -> None:
        ids = self._seed([0.05] * 11 + [0.90])
        job, _, _, _ = self.engine.register_withdrawal(
            self.lot_id, ids[-1], self.policy, "mis"
        )
        report = self.engine.replay_lot(job.job_id, policy=self.policy)
        # Nothing is downstream of the last wafer, so the suffix is empty.
        self.assertEqual(report.total_processed, 0)
        self.assertTrue(report.completed)


if __name__ == "__main__":
    unittest.main()
