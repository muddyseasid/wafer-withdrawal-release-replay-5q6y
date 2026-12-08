"""Numerically stable probability calibration, monotone fitting, and OOD wafer rejection."""

from __future__ import annotations

import math
from typing import Sequence

from wafer_probe_stat.blindspot_ipw_corrector.contracts import WaferYieldCorrection
from wafer_probe_stat.fab_policy_wal.contracts import PolicyBundle
from wafer_probe_stat.wafer_scale_norm.contracts import WaferNormalizationResult

from .contracts import (
    CalibrationFitReport,
    FailureModeClass,
    MonotoneBin,
    WaferCalibrationResult,
)


def safe_logistic(x: float) -> float:
    xf = float(x)
    if math.isnan(xf):
        raise ValueError("Input logit cannot be NaN")
    if xf >= 700.0:
        return 1.0
    if xf <= -700.0:
        return 0.0
    if xf >= 0.0:
        return 1.0 / (1.0 + math.exp(-xf))
    ex = math.exp(xf)
    return ex / (1.0 + ex)


def safe_log_logistic(x: float) -> float:
    xf = float(x)
    if xf >= 0.0:
        return -math.log1p(math.exp(-min(xf, 700.0)))
    if xf < -700.0:
        return xf
    return xf - math.log1p(math.exp(xf))


def safe_logsumexp(logits: Sequence[float]) -> float:
    if not logits:
        raise ValueError("safe_logsumexp requires at least one logit")
    vals = [float(z) for z in logits]
    if any(math.isnan(z) for z in vals):
        raise ValueError("Logits cannot contain NaN")
    peak = max(vals)
    if math.isinf(peak):
        return peak
    shifted_sum = math.fsum(math.exp(z - peak) for z in vals)
    return peak + math.log(shifted_sum)


def safe_softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    lse = safe_logsumexp(logits)
    probs = [math.exp(max(-745.0, float(z) - lse)) for z in logits]
    total = math.fsum(probs)
    if total <= 0.0:
        return [1.0 / len(probs) for _ in probs]
    return [p / total for p in probs]


def compute_brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    if not probs or len(probs) != len(labels):
        return 0.0
    return math.fsum((float(p) - float(y)) ** 2 for p, y in zip(probs, labels)) / len(probs)


def compute_expected_calibration_error(
    probs: Sequence[float], labels: Sequence[int], num_bins: int = 10
) -> float:
    n = len(probs)
    if n == 0 or n != len(labels):
        return 0.0
    bins_p: list[list[float]] = [[] for _ in range(num_bins)]
    bins_y: list[list[float]] = [[] for _ in range(num_bins)]
    for p, y in zip(probs, labels):
        pf = max(0.0, min(1.0, float(p)))
        idx = min(num_bins - 1, int(pf * num_bins))
        bins_p[idx].append(pf)
        bins_y[idx].append(float(y))
    ece = 0.0
    for bp, by in zip(bins_p, bins_y):
        if not bp:
            continue
        avg_conf = math.fsum(bp) / len(bp)
        avg_acc = math.fsum(by) / len(by)
        ece += (len(bp) / n) * abs(avg_conf - avg_acc)
    return ece


def fit_monotone_blocks(
    scores: Sequence[float], labels: Sequence[int]
) -> tuple[MonotoneBin, ...]:
    """Fit non-decreasing piecewise probability mapping over sorted score-label pairs."""
    if not scores or len(scores) != len(labels):
        return ()
    paired = sorted((float(s), float(y)) for s, y in zip(scores, labels))
    # Each block: [sum_y, count, max_score]
    blocks: list[list[float]] = []
    for score, label in paired:
        blocks.append([label, 1.0, score])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean <= curr_mean:
                break
            merged_y = blocks[-2][0] + blocks[-1][0]
            merged_n = blocks[-2][1] + blocks[-1][1]
            merged_hi = blocks[-1][2]
            blocks.pop()
            blocks[-1] = [merged_y, merged_n, merged_hi]
    result: list[MonotoneBin] = []
    for idx, (sum_y, cnt, hi) in enumerate(blocks):
        upper = 1.0 if idx == len(blocks) - 1 else max(0.0, min(1.0, hi))
        val = max(0.001, min(0.999, sum_y / cnt))
        result.append(MonotoneBin(upper=upper, value=val))
    return tuple(result)


def apply_monotone_bins(prob: float, bins: Sequence[MonotoneBin]) -> float:
    pf = max(0.0, min(1.0, float(prob)))
    if not bins:
        return pf
    ordered = sorted(bins, key=lambda b: b.upper)
    prev_upper = 0.0
    prev_val = ordered[0].value * 0.5
    for b in ordered:
        if pf <= b.upper:
            span = b.upper - prev_upper
            if span <= 1e-12:
                return max(0.0, min(1.0, b.value))
            frac = (pf - prev_upper) / span
            interp = prev_val + frac * (b.value - prev_val)
            return max(0.0, min(1.0, interp))
        prev_upper = b.upper
        prev_val = b.value
    return max(0.0, min(1.0, ordered[-1].value))


def fit_temperature_and_monotone(
    logits: Sequence[float], labels: Sequence[int]
) -> CalibrationFitReport:
    if not logits or len(logits) != len(labels):
        raise ValueError("Non-empty equal-length logits and labels are required")
    raw_probs = [safe_logistic(z) for z in logits]
    ece_before = compute_expected_calibration_error(raw_probs, labels)
    brier_before = compute_brier_score(raw_probs, labels)

    def nll(temp: float, bias: float) -> float:
        total = 0.0
        inv_t = 1.0 / temp
        for z, y in zip(logits, labels):
            scaled = (float(z) + bias) * inv_t
            if y:
                total -= safe_log_logistic(scaled)
            else:
                total -= safe_log_logistic(-scaled)
        return total / len(logits)

    best_temp = 1.0
    best_bias = 0.0
    best_loss = nll(best_temp, best_bias)
    for t_step in range(5, 81):
        cand_t = t_step * 0.1
        for b_step in range(-20, 21):
            cand_b = b_step * 0.15
            loss = nll(cand_t, cand_b)
            if loss < best_loss:
                best_loss = loss
                best_temp = cand_t
                best_bias = cand_b

    # Fine refinement around coarse optimum
    for dt in (-0.06, -0.03, 0.0, 0.03, 0.06):
        cand_t = max(0.2, best_temp + dt)
        for db in (-0.08, -0.04, 0.0, 0.04, 0.08):
            cand_b = best_bias + db
            loss = nll(cand_t, cand_b)
            if loss < best_loss:
                best_loss = loss
                best_temp = cand_t
                best_bias = cand_b

    temp_probs = [safe_logistic((float(z) + best_bias) / best_temp) for z in logits]
    bins = fit_monotone_blocks(temp_probs, labels)
    cal_probs = [apply_monotone_bins(p, bins) for p in temp_probs]
    return CalibrationFitReport(
        sample_count=len(logits),
        fitted_temperature=best_temp,
        fitted_intercept=best_bias,
        ece_before=ece_before,
        ece_after=compute_expected_calibration_error(cal_probs, labels),
        brier_before=brier_before,
        brier_after=compute_brier_score(cal_probs, labels),
        monotone_bins=bins,
    )


class YieldLogitCalibrator:
    """Calibrates wafer defect risk scores and rejects out-of-distribution wafers."""

    def __init__(self) -> None:
        self._cache_key: tuple[int, str] | None = None
        self._temperature = 1.0
        self._intercept = 0.0
        self._ood_energy_th = 4.8
        self._ood_z_th = 5.5
        self._min_coverage = 0.35
        self._bins: tuple[MonotoneBin, ...] = ()

    def invalidate_cache(self) -> None:
        self._cache_key = None

    def _sync_policy(self, policy: PolicyBundle) -> None:
        key = (policy.version, policy.policy_hash)
        if self._cache_key == key:
            return
        cfg = policy.calibration
        self._temperature = max(0.1, float(cfg.get("temperature", 1.35)))
        self._intercept = float(cfg.get("intercept", -1.85))
        self._ood_energy_th = float(cfg.get("ood_energy_threshold", 4.8))
        self._ood_z_th = float(cfg.get("ood_z_threshold", 5.5))
        self._min_coverage = float(cfg.get("min_coverage_ratio", 0.35))
        raw_bins = cfg.get("monotone_bins") or []
        self._bins = tuple(MonotoneBin.from_dict(item) for item in raw_bins)
        self._cache_key = key

    def calibrate_wafer(
        self,
        norm_result: WaferNormalizationResult,
        yield_corr: WaferYieldCorrection,
        policy: PolicyBundle,
        override_raw_logit: float | None = None,
    ) -> WaferCalibrationResult:
        self._sync_policy(policy)

        fail_rate = max(1e-5, min(1.0 - 1e-5, yield_corr.eb_ipw_fail_rate))
        fail_log_odds = math.log(fail_rate / (1.0 - fail_rate))

        edge_fail = yield_corr.ring_estimates["edge_bevel"].shrunk_fail_rate
        center_fail = yield_corr.ring_estimates["center"].shrunk_fail_rate
        edge_grad = max(0.0, edge_fail - center_fail)
        outer_z = norm_result.ring_summaries["outer_ring"].mean_abs_z
        edge_z = norm_result.ring_summaries["edge_bevel"].mean_abs_z

        if override_raw_logit is not None:
            raw_logit = float(override_raw_logit)
        else:
            raw_logit = (
                0.85 * (fail_log_odds + 2.8)
                + 0.72 * norm_result.wafer_composite_score
                + 2.4 * edge_grad
                + 1.2 * max(0.0, yield_corr.yield_bias_delta)
            )

        mode_logits = {
            FailureModeClass.PASS_NOMINAL.value: 1.6 - 0.9 * norm_result.wafer_composite_score - 4.0 * fail_rate,
            FailureModeClass.EDGE_ROLLOFF.value: -0.4 + 6.5 * edge_grad + 0.45 * edge_z,
            FailureModeClass.RING_EXCURSION.value: -0.8 + 0.75 * outer_z + 0.35 * norm_result.wafer_max_abs_z,
            FailureModeClass.SYSTEMATIC_SHIFT.value: -1.1 + 0.95 * norm_result.wafer_mean_energy,
            FailureModeClass.RANDOM_DEFECT.value: -0.9 + 5.0 * center_fail + 0.3 * norm_result.wafer_composite_score,
        }
        ordered_keys = list(mode_logits.keys())
        scaled_mode_logits = [mode_logits[k] / self._temperature for k in ordered_keys]
        mode_prob_list = safe_softmax(scaled_mode_logits)
        mode_probs = {k: p for k, p in zip(ordered_keys, mode_prob_list)}
        dominant_key = max(ordered_keys, key=lambda k: mode_probs[k])
        free_energy = -self._temperature * safe_logsumexp(scaled_mode_logits)

        raw_prob = safe_logistic(raw_logit)
        temp_prob = safe_logistic((raw_logit + self._intercept) / self._temperature)
        calibrated = apply_monotone_bins(temp_prob, self._bins)

        ood_reasons: list[str] = []
        if norm_result.wafer_mean_energy > self._ood_energy_th:
            ood_reasons.append("OOD_ENERGY_EXCEEDED")
        if norm_result.wafer_max_raw_z > self._ood_z_th:
            ood_reasons.append("OOD_ZSCORE_EXCEEDED")
        if yield_corr.ring_coverage_ratio < self._min_coverage:
            ood_reasons.append("RING_COVERAGE_TOO_LOW")
        if yield_corr.total_decided_dies == 0:
            ood_reasons.append("NO_OBSERVED_DIES")

        ood_score = max(
            norm_result.wafer_mean_energy / max(self._ood_energy_th, 1e-6),
            norm_result.wafer_max_raw_z / max(self._ood_z_th, 1e-6),
            (1.0 - yield_corr.ring_coverage_ratio) / max(1.0 - self._min_coverage, 1e-6),
        )
        is_ood = len(ood_reasons) > 0
        if is_ood:
            calibrated = max(calibrated, 0.55)

        return WaferCalibrationResult(
            lot_id=norm_result.lot_id,
            wafer_id=norm_result.wafer_id,
            policy_version=policy.version,
            policy_hash=policy.policy_hash,
            raw_logit=raw_logit,
            raw_prob=raw_prob,
            temp_scaled_prob=temp_prob,
            calibrated_defect_prob=calibrated,
            mode_logits=mode_logits,
            mode_probs=mode_probs,
            dominant_mode=FailureModeClass(dominant_key),
            free_energy=free_energy,
            ood_score=ood_score,
            is_ood=is_ood,
            ood_reasons=tuple(ood_reasons),
        )

    def calibrate_batch(
        self,
        items: Sequence[tuple[WaferNormalizationResult, WaferYieldCorrection]],
        policy: PolicyBundle,
    ) -> list[WaferCalibrationResult]:
        return [self.calibrate_wafer(norm_res, yield_corr, policy) for norm_res, yield_corr in items]
