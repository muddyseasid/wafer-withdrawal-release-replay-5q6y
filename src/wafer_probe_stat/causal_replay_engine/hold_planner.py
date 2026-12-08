"""Provisional hold planning during a causal replay.

When an erroneous wafer is withdrawn, the drift recomputation that follows makes
the pre-withdrawal verdicts of downstream (later event-time) wafers potentially
stale. Holding the *whole* lot would stall the station's outbound flow, while
releasing every wafer risks an escape. This planner resolves the trade-off with
an explicit, deterministic rule:

* Wafers strictly earlier than the withdrawn wafer are causally unaffected and
  are never touched (their original verdicts stay valid).
* Among the affected downstream wafers, ones that could not leave the station
  anyway (engineering hold / stop / retest / OOD) already consume no outbound
  capacity and never use hold quota.
* Only affected wafers whose *current* verdict is RELEASE are candidates for a
  provisional hold. They are ranked by escape risk (highest calibrated defect
  probability first, then drift severity, then event time, then wafer id) and
  the riskiest ``hold_quota`` are provisionally held. The rest remain
  releasable so the station keeps moving, and are simply re-judged as the
  replay catches up.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from wafer_probe_stat.fab_policy_wal import WaferFeatureSnapshot, WaferGateStatus

from .contracts import HoldPlan

# Actions that may physically leave the station. Everything else is already
# blocked and therefore must not consume provisional-hold capacity.
SHIPPABLE_ACTIONS: frozenset[str] = frozenset({"RELEASE"})

_DRIFT_RISK_RANK: Mapping[str, int] = {
    "ALERT": 3,
    "WARN": 2,
    "STABLE": 1,
    "EMPTY_WINDOW": 0,
}


class ReplayHoldPlanner:
    def __init__(self, hold_quota: int = 3) -> None:
        self.hold_quota = max(0, int(hold_quota))

    def plan(
        self,
        job_id: str,
        lot_id: str,
        recalculate_from_ts: float,
        affected_features: Sequence[WaferFeatureSnapshot],
        current_actions: Mapping[str, str],
    ) -> HoldPlan:
        affected = [
            snap
            for snap in affected_features
            if snap.event_ts >= recalculate_from_ts
        ]
        affected.sort(key=lambda s: (s.event_ts, s.wafer_id))

        shippable: list[WaferFeatureSnapshot] = []
        non_shipping: list[WaferFeatureSnapshot] = []
        for snap in affected:
            action = current_actions.get(snap.wafer_id)
            if action in SHIPPABLE_ACTIONS:
                shippable.append(snap)
            else:
                non_shipping.append(snap)

        # Riskiest releasable wafer first.
        shippable.sort(
            key=lambda s: (
                -s.calibrated_defect_prob,
                -_DRIFT_RISK_RANK.get(_infer_drift_bucket(s), 0),
                s.event_ts,
                s.wafer_id,
            )
        )
        held = shippable[: self.hold_quota]
        held_ids = {s.wafer_id for s in held}
        releasable_pending = [s for s in shippable if s.wafer_id not in held_ids]

        return HoldPlan(
            job_id=job_id,
            lot_id=lot_id,
            recalculate_from_ts=float(recalculate_from_ts),
            hold_quota=self.hold_quota,
            held_wafer_ids=tuple(s.wafer_id for s in held),
            releasable_pending_wafer_ids=tuple(s.wafer_id for s in releasable_pending),
            non_shipping_wafer_ids=tuple(s.wafer_id for s in non_shipping),
            untouched_wafer_ids=(),
        )

    @staticmethod
    def gate_for(
        plan: HoldPlan, wafer_id: str
    ) -> WaferGateStatus:
        if wafer_id in plan.held_wafer_ids:
            return WaferGateStatus.PROVISIONAL_HOLD
        if wafer_id in (
            plan.releasable_pending_wafer_ids + plan.non_shipping_wafer_ids
        ):
            return WaferGateStatus.RELEASABLE
        return WaferGateStatus.FINALIZED


def _infer_drift_bucket(snap: WaferFeatureSnapshot) -> str:
    # Feature snapshots do not store a drift label; the arbiter context at
    # replay time supplies the authoritative level. Here we only need a stable
    # coarse risk ordering, so OOD wafers are treated as highest concern.
    return "ALERT" if snap.is_ood else "STABLE"
