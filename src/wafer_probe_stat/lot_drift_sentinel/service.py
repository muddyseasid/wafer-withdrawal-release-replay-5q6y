"""Sliding-window lot spatial drift sentinel with causal event-time barriers and WAL checkpoints."""

from __future__ import annotations

import math
import time
from typing import Mapping, Sequence

from wafer_probe_stat.blindspot_ipw_corrector.contracts import WaferYieldCorrection
from wafer_probe_stat.die_stream_ingest.contracts import VALID_RINGS
from wafer_probe_stat.fab_policy_wal.contracts import DriftCheckpoint, PolicyBundle
from wafer_probe_stat.fab_policy_wal.service import FabPolicyWalStore
from wafer_probe_stat.radial_moments_engine.service import optimal_bipartite_assignment
from wafer_probe_stat.wafer_scale_norm.contracts import WaferNormalizationResult
from wafer_probe_stat.yield_logit_calibrator.contracts import WaferCalibrationResult

from .contracts import DriftLevel, LotDriftReport, WaferDriftEntry


def _smooth_distribution(raw_weights: Sequence[float], floor: float = 1e-4) -> list[float]:
    floored = [max(floor, float(v)) for v in raw_weights]
    total = math.fsum(floored)
    if total <= 0.0:
        n = max(1, len(floored))
        return [1.0 / n for _ in range(n)]
    return [v / total for v in floored]


def compute_safe_psi(expected: Sequence[float], actual: Sequence[float], floor: float = 1e-4) -> float:
    if not expected or len(expected) != len(actual):
        return 0.0
    p = _smooth_distribution(expected, floor=floor)
    q = _smooth_distribution(actual, floor=floor)
    terms = [(qi - pi) * math.log(qi / pi) for pi, qi in zip(p, q)]
    return max(0.0, math.fsum(terms))


def compute_safe_js_divergence(
    expected: Sequence[float], actual: Sequence[float], floor: float = 1e-4
) -> float:
    if not expected or len(expected) != len(actual):
        return 0.0
    p = _smooth_distribution(expected, floor=floor)
    q = _smooth_distribution(actual, floor=floor)
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    kl_pm = math.fsum(pi * math.log(pi / mi) for pi, mi in zip(p, m))
    kl_qm = math.fsum(qi * math.log(qi / mi) for qi, mi in zip(q, m))
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def aligned_site_profile_divergence(
    baseline_profiles: Mapping[str, Sequence[float]],
    current_profiles: Mapping[str, Sequence[float]],
) -> float:
    """Compute permutation-invariant spatial divergence across multi-site probe heads."""
    if not baseline_profiles or not current_profiles:
        return 0.0
    base_keys = sorted(baseline_profiles.keys())
    curr_keys = sorted(current_profiles.keys())
    dim = max(len(base_keys), len(curr_keys))
    vec_len = len(next(iter(baseline_profiles.values())))
    zero_vec = [0.0] * vec_len
    cost = [[0.0 for _ in range(dim)] for _ in range(dim)]
    for i in range(dim):
        v_base = baseline_profiles[base_keys[i]] if i < len(base_keys) else zero_vec
        for j in range(dim):
            v_curr = current_profiles[curr_keys[j]] if j < len(curr_keys) else zero_vec
            cost[i][j] = compute_safe_js_divergence(v_base, v_curr)
    _, total_cost = optimal_bipartite_assignment(cost)
    return total_cost / dim


class LotDriftSentinel:
    """Tracks per-lot sliding-window spatial yield drift with causal ordering and version isolation."""

    def __init__(self, policy_store: FabPolicyWalStore | None = None) -> None:
        self._store = policy_store
        self._lot_version_keys: dict[str, tuple[int, str]] = {}
        self._lot_entries: dict[str, dict[str, WaferDriftEntry]] = {}
        self._stale_purges = 0

    @property
    def stale_purge_count(self) -> int:
        return self._stale_purges

    def clear_lot_state(self, lot_id: str) -> None:
        self._lot_version_keys.pop(lot_id, None)
        self._lot_entries.pop(lot_id, None)

    def purge_stale_states(self, active_policy: PolicyBundle) -> int:
        active_key = (active_policy.version, active_policy.policy_hash)
        removed = 0
        for lot_id in list(self._lot_version_keys.keys()):
            if self._lot_version_keys[lot_id] != active_key:
                self._lot_version_keys.pop(lot_id, None)
                self._lot_entries.pop(lot_id, None)
                removed += 1
        self._stale_purges += removed
        if self._store is not None:
            self._store.purge_stale_drift_checkpoints(active_policy.version, active_policy.policy_hash)
        return removed

    def _ensure_lot_synced(self, lot_id: str, policy: PolicyBundle) -> dict[str, WaferDriftEntry]:
        key = (policy.version, policy.policy_hash)
        prev_key = self._lot_version_keys.get(lot_id)
        if prev_key is not None and prev_key != key:
            self._lot_entries.pop(lot_id, None)
            self._stale_purges += 1
        if lot_id not in self._lot_entries:
            loaded: dict[str, WaferDriftEntry] = {}
            if self._store is not None:
                ckpt = self._store.load_drift_checkpoint(lot_id, policy.version, policy.policy_hash)
                if ckpt is not None:
                    for raw in ckpt.state.get("entries", []):
                        entry = WaferDriftEntry.from_dict(raw)
                        if entry.policy_version == policy.version and entry.policy_hash == policy.policy_hash:
                            loaded[entry.wafer_id] = entry
            self._lot_entries[lot_id] = loaded
        self._lot_version_keys[lot_id] = key
        return self._lot_entries[lot_id]

    @staticmethod
    def _baseline_ring_fail_vector(policy: PolicyBundle) -> tuple[list[float], float]:
        vec: list[float] = []
        pop_fail = 0.0
        pop_total = 0.0
        for ring in VALID_RINGS:
            spec = policy.ring_specs[ring]
            vec.append(spec.prior_fail_rate)
            pop_fail += spec.population_dies * spec.prior_fail_rate
            pop_total += spec.population_dies
        baseline_yield = 1.0 - (pop_fail / max(1.0, pop_total))
        return vec, baseline_yield

    def observe_wafer(
        self,
        lot_id: str,
        wafer_id: str,
        event_ts: float,
        site_head_id: str,
        norm_result: WaferNormalizationResult,
        yield_corr: WaferYieldCorrection,
        calib_result: WaferCalibrationResult,
        policy: PolicyBundle,
        persist_checkpoint: bool = True,
    ) -> LotDriftReport:
        entries = self._ensure_lot_synced(lot_id, policy)
        ring_fails = {
            ring: yield_corr.ring_estimates[ring].shrunk_fail_rate for ring in VALID_RINGS
        }
        all_pass = yield_corr.total_decided_dies > 0 and yield_corr.raw_fail_rate <= 1e-12
        all_fail = yield_corr.total_decided_dies > 0 and yield_corr.raw_fail_rate >= 1.0 - 1e-12
        entries[wafer_id] = WaferDriftEntry(
            wafer_id=wafer_id,
            event_ts=float(event_ts),
            eb_ipw_yield=yield_corr.eb_ipw_yield_est,
            raw_yield=yield_corr.raw_yield_est,
            mean_composite_z=norm_result.wafer_composite_score,
            ring_fail_rates=ring_fails,
            site_head_id=site_head_id,
            calibrated_defect_prob=calib_result.calibrated_defect_prob,
            policy_version=policy.version,
            policy_hash=policy.policy_hash,
            all_pass=all_pass,
            all_fail=all_fail,
        )
        win_cap = max(1, int(policy.drift.get("window_size", 12)))
        max_keep = win_cap * 4
        if len(entries) > max_keep:
            ordered_ids = [
                e.wafer_id
                for e in sorted(entries.values(), key=lambda item: (item.event_ts, item.wafer_id))
            ]
            for drop_id in ordered_ids[: len(ordered_ids) - max_keep]:
                entries.pop(drop_id, None)
        report = self.evaluate_as_of(lot_id, as_of_ts=float(event_ts), policy=policy)
        if persist_checkpoint:
            self._persist_checkpoint(lot_id, policy, entries, report)
        return report

    def retract_wafer(
        self, lot_id: str, wafer_id: str, policy: PolicyBundle
    ) -> tuple[bool, LotDriftReport]:
        entries = self._ensure_lot_synced(lot_id, policy)
        removed = entries.pop(wafer_id, None) is not None
        latest_ts = max((e.event_ts for e in entries.values()), default=0.0)
        report = self.evaluate_as_of(lot_id, as_of_ts=latest_ts, policy=policy)
        self._persist_checkpoint(lot_id, policy, entries, report)
        return removed, report

    def _classify_window_metrics(
        self,
        window: Sequence[WaferDriftEntry],
        policy: PolicyBundle,
    ) -> tuple[DriftLevel, float, float, float, float, float, list[str], float]:
        base_ring_vec, base_yield = self._baseline_ring_fail_vector(policy)
        if not window:
            return (
                DriftLevel.EMPTY_WINDOW,
                0.0,
                0.0,
                0.0,
                base_yield,
                base_yield,
                ["EMPTY_DRIFT_WINDOW"],
                0.0,
            )

        degenerate_flags: list[str] = []
        if all(e.all_pass for e in window):
            degenerate_flags.append("ALL_PASS_DEGENERATE")
        if all(e.all_fail for e in window):
            degenerate_flags.append("ALL_FAIL_DEGENERATE")

        mean_ring_vec = [
            math.fsum(e.ring_fail_rates.get(r, 0.0) for e in window) / len(window)
            for r in VALID_RINGS
        ]
        # Construct 5-bin full-wafer outcome distribution: 4 ring fail shares + overall pass mass
        base_mass = [
            base_ring_vec[i] * policy.ring_specs[r].population_dies
            for i, r in enumerate(VALID_RINGS)
        ]
        total_pop = float(sum(policy.ring_specs[r].population_dies for r in VALID_RINGS))
        base_dist = base_mass + [max(0.0, total_pop - math.fsum(base_mass))]
        curr_mass = [
            mean_ring_vec[i] * policy.ring_specs[r].population_dies
            for i, r in enumerate(VALID_RINGS)
        ]
        curr_dist = curr_mass + [max(0.0, total_pop - math.fsum(curr_mass))]

        psi = compute_safe_psi(base_dist, curr_dist)
        js = compute_safe_js_divergence(base_dist, curr_dist)

        mean_yield = math.fsum(e.eb_ipw_yield for e in window) / len(window)
        yield_drop = base_yield - mean_yield

        site_groups: dict[str, list[list[float]]] = {}
        for e in window:
            site_groups.setdefault(e.site_head_id, []).append(
                [e.ring_fail_rates.get(r, 0.0) for r in VALID_RINGS]
            )
        curr_site_profiles = {
            sid: [math.fsum(v[idx] for v in vecs) / len(vecs) for idx in range(len(VALID_RINGS))]
            for sid, vecs in site_groups.items()
        }
        base_site_profiles = {sid: base_ring_vec for sid in curr_site_profiles}
        site_div = aligned_site_profile_divergence(base_site_profiles, curr_site_profiles)

        drift_cfg = policy.drift
        warn_psi = float(drift_cfg.get("warn_psi", 0.15))
        alert_psi = float(drift_cfg.get("alert_psi", 0.28))
        warn_drop = float(drift_cfg.get("warn_yield_drop", 0.035))
        alert_drop = float(drift_cfg.get("alert_yield_drop", 0.070))

        if psi >= alert_psi or yield_drop >= alert_drop or "ALL_FAIL_DEGENERATE" in degenerate_flags:
            level = DriftLevel.ALERT
        elif psi >= warn_psi or yield_drop >= warn_drop:
            level = DriftLevel.WARN
        else:
            level = DriftLevel.STABLE

        return level, psi, js, yield_drop, mean_yield, base_yield, degenerate_flags, site_div

    def evaluate_as_of(
        self, lot_id: str, as_of_ts: float, policy: PolicyBundle
    ) -> LotDriftReport:
        entries = self._ensure_lot_synced(lot_id, policy)
        win_cap = max(1, int(policy.drift.get("window_size", 12)))
        causal_timeline = sorted(
            (e for e in entries.values() if e.event_ts <= float(as_of_ts)),
            key=lambda item: (item.event_ts, item.wafer_id),
        )
        window = causal_timeline[-win_cap:]
        level, psi, js, y_drop, mean_y, base_y, flags, site_div = self._classify_window_metrics(
            window, policy
        )

        consecutive_alerts = 0
        if level == DriftLevel.ALERT and causal_timeline:
            consecutive_alerts = 1
            for end_idx in range(len(causal_timeline) - 1, 0, -1):
                prefix_win = causal_timeline[max(0, end_idx - win_cap) : end_idx]
                step_level, *_ = self._classify_window_metrics(prefix_win, policy)
                if step_level == DriftLevel.ALERT:
                    consecutive_alerts += 1
                else:
                    break

        return LotDriftReport(
            lot_id=lot_id,
            policy_version=policy.version,
            policy_hash=policy.policy_hash,
            as_of_ts=float(as_of_ts),
            window_size=len(window),
            drift_level=level,
            psi_score=psi,
            js_divergence=js,
            yield_drop=y_drop,
            mean_window_yield=mean_y,
            baseline_yield=base_y,
            consecutive_alerts=consecutive_alerts,
            aligned_site_divergence=site_div,
            degenerate_flags=tuple(flags),
            included_wafer_ids=tuple(e.wafer_id for e in window),
        )

    def _persist_checkpoint(
        self,
        lot_id: str,
        policy: PolicyBundle,
        entries: dict[str, WaferDriftEntry],
        report: LotDriftReport,
    ) -> None:
        if self._store is None:
            return
        win_cap = max(1, int(policy.drift.get("window_size", 12)))
        ordered = sorted(entries.values(), key=lambda item: (item.event_ts, item.wafer_id))
        kept = ordered[-(win_cap * 3) :]
        ckpt = DriftCheckpoint(
            lot_id=lot_id,
            policy_version=policy.version,
            policy_hash=policy.policy_hash,
            last_event_ts=kept[-1].event_ts if kept else 0.0,
            window_count=report.window_size,
            consecutive_alerts=report.consecutive_alerts,
            state={"entries": [e.to_dict() for e in kept]},
            updated_ts=time.time(),
        )
        self._store.save_drift_checkpoint(ckpt)
