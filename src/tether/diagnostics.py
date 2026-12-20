"""Target-level bootstrap, agreement, amplitude and coverage diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    'BootstrapContrastResult',
    'ConformalCoverageResult',
    'MetricAgreementResult',
    'conformal_study_cap',
    'de_sign_accuracy',
    'evaluate_metric_agreement',
    'oracle_amplitude_slope',
    'paired_target_bootstrap',
    'split_conformal_coverage',
]

_Float = NDArray[np.float64]
_Bool = NDArray[np.bool_]


@dataclass(frozen=True)
class BootstrapContrastResult:
    """Paired relative loss reduction and percentile confidence limits.

    Attributes:
        d_rel: Relative reduction in mean loss.
        lo: Nominal lower confidence limit.
        hi: Nominal upper confidence limit.
        lo_bonf: Bonferroni-adjusted lower confidence limit.
        hi_bonf: Bonferroni-adjusted upper confidence limit.
        verdict: Decision using the nominal interval.
        bonferroni_disagrees: Whether adjustment changes support.
        n_targets: Number of paired targets.
        n_valid: Number of bootstrap draws with positive reference mean.
    """

    d_rel: float
    lo: float
    hi: float
    lo_bonf: float
    hi_bonf: float
    verdict: str
    bonferroni_disagrees: bool
    n_targets: int
    n_valid: int


@dataclass(frozen=True)
class MetricAgreementResult:
    """Agreement between weighted and unweighted loss reductions.

    Attributes:
        disagrees: Whether the two reductions have strictly opposite signs.
        status: Human-readable agreement classification.
        note: Interpretation of opposite-sign reductions.
    """

    disagrees: bool
    status: str
    note: str


@dataclass(frozen=True)
class ConformalCoverageResult:
    """Observed target coverage and its bootstrap uncertainty.

    Attributes:
        coverage: Fraction of test scores at or below the cutoff.
        lo: Lower 95% target-bootstrap confidence limit.
        hi: Upper 95% target-bootstrap confidence limit.
        n_covered: Number of covered test targets.
        n_total: Number of evaluated test targets.
        finite_sample_cap: Optional Dunn et al. (2023) k / (k + 1) finite-rank reference.
    """

    coverage: float
    lo: float
    hi: float
    n_covered: int
    n_total: int
    finite_sample_cap: float | None


def _count(value: int, name: str) -> int:
    """Validate a positive integer count, including NumPy integers."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a positive integer')
    try:
        n = index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be a positive integer') from exc
    if n < 1:
        raise ValueError(f'{name} must be a positive integer')
    return n


def _vector(values: ArrayLike, name: str) -> _Float:
    """Convert a nonempty finite vector to double precision."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError(f'{name} must be a nonempty finite vector')
    return x


def _masked(
    pred: ArrayLike,
    truth: ArrayLike,
    mask: ArrayLike,
) -> tuple[_Float, _Float, _Bool]:
    """Align predictions, observations and a broadcastable inclusion mask."""
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    if p.ndim not in (1, 2) or p.shape != y.shape:
        raise ValueError('pred and truth must have matching (G,) or (T, G) shapes')
    m = np.broadcast_to(np.asarray(mask), p.shape)
    valid = np.isfinite(m) & m.astype(bool) & np.isfinite(p) & np.isfinite(y)
    return p, y, valid


def paired_target_bootstrap(
    loss_arm: ArrayLike,
    loss_ref: ArrayLike,
    *,
    n_resamples: int = 10_000,
    seed: int = 20261107,
    alpha: float = 0.05,
    bonferroni_m: int = 1,
    practical_margin: float = 0.0,
) -> BootstrapContrastResult:
    """Estimate relative loss reduction by resampling aligned target pairs.

    The estimand is 1 - mean(loss_arm) / mean(loss_ref). Each draw uses
    identical target indices for both arms. Positive values indicate lower
    candidate loss. The reported intervals describe target-level variation.

    Args:
        loss_arm: Finite per-target candidate losses.
        loss_ref: Finite reference losses in the same order, with positive mean.
        n_resamples: Number of paired draws before denominator filtering.
        seed: Seed for a local NumPy random generator.
        alpha: Two-sided nominal error probability.
        bonferroni_m: Family size for the additional adjusted interval.
        practical_margin: Fractional gain the nominal lower limit must exceed.

    Returns:
        Reduction from the ratio of means and both percentile intervals.
        Draws with nonpositive reference mean are discarded. If none remain,
        limits are NaN and the verdict is inconclusive.

    Raises:
        ValueError: If the vectors, reference mean or settings are invalid.
    """
    arm = _vector(loss_arm, 'loss_arm')
    ref = _vector(loss_ref, 'loss_ref')
    if arm.shape != ref.shape or ref.mean() <= 0:
        raise ValueError('paired losses require equal lengths and positive reference mean')
    draws = _count(n_resamples, 'n_resamples')
    m = _count(bonferroni_m, 'bonferroni_m')
    if not 0 < alpha < 1:
        raise ValueError('alpha must be between zero and one')
    if not np.isfinite(practical_margin) or practical_margin < 0:
        raise ValueError('practical_margin must be finite and nonnegative')

    n = len(ref)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    den = ref[idx].mean(axis=1)
    keep = den > 0
    gains = 1.0 - arm[idx].mean(axis=1)[keep] / den[keep]

    tail = alpha / 2
    if gains.size:
        limits = np.quantile(gains, [tail, 1 - tail, tail / m, 1 - tail / m])
        lo, hi, lo_bonf, hi_bonf = map(float, limits)
    else:
        lo = hi = lo_bonf = hi_bonf = float('nan')

    supported = lo > practical_margin
    verdict = 'Inconclusive'
    if supported:
        verdict = 'Supported'
    elif hi < 0:
        verdict = 'Refuted'

    return BootstrapContrastResult(
        d_rel=float(1.0 - arm.mean() / ref.mean()),
        lo=lo,
        hi=hi,
        lo_bonf=lo_bonf,
        hi_bonf=hi_bonf,
        verdict=verdict,
        bonferroni_disagrees=bool(supported != (lo_bonf > practical_margin)),
        n_targets=n,
        n_valid=int(gains.size),
    )


def evaluate_metric_agreement(
    wmse_d_rel: float,
    mse_d_rel: float,
) -> MetricAgreementResult:
    """Check whether weighted and plain MSE gains point in opposite directions.

    Args:
        wmse_d_rel: Relative reduction in weighted mean squared error.
        mse_d_rel: Relative reduction in plain mean squared error.

    Returns:
        Agreement classification and interpretation. Zero is neutral.

    Raises:
        ValueError: If either gain is nonfinite.
    """
    if not np.isfinite([wmse_d_rel, mse_d_rel]).all():
        raise ValueError('both gains must be finite')
    opposite = bool(wmse_d_rel < 0 < mse_d_rel or mse_d_rel < 0 < wmse_d_rel)
    return MetricAgreementResult(
        disagrees=opposite,
        status='Out (metric disagreement)' if opposite else 'Concordant',
        note='Opposite-sign gains do not support a uniform gain across measured genes.',
    )


def oracle_amplitude_slope(
    pred: ArrayLike,
    truth: ArrayLike,
    mask: ArrayLike,
    weights: ArrayLike | None = None,
) -> float:
    """Fit one signed least-squares slope through the origin for evaluation.

    Args:
        pred: Predictions with shape (G,) or (T, G).
        truth: Observations matching pred.
        mask: Inclusion mask broadcastable to pred.
        weights: Optional nonnegative weights broadcastable to pred.

    Returns:
        Sum of w*p*y divided by sum of w*p*p across all selected finite
        entries, or NaN for a nonpositive denominator. Negative slopes
        indicate reversal. A nonnegative constrained fit can be obtained
        by clipping a finite result at zero.

    Raises:
        ValueError: If array shapes are incompatible.

    Notes:
        This diagnostic uses observed outcomes and must remain separate
        from prediction and calibration on held-out data.
    """
    p, y, valid = _masked(pred, truth, mask)
    w = np.broadcast_to(
        np.asarray(1.0 if weights is None else weights, dtype=np.float64),
        p.shape,
    )
    valid &= np.isfinite(w)
    wp = w[valid] * p[valid]
    den = np.sum(wp * p[valid])
    if den <= 0:
        return float('nan')
    return float(np.sum(wp * y[valid]) / den)


def conformal_study_cap(n_cal_studies: int) -> float:
    """Return the Dunn et al. (2023) k / (k + 1) finite-rank reference level.

    Args:
        n_cal_studies: Number of independent calibration studies.

    Returns:
        The finite-rank reference n / (n + 1) for obtaining nontrivial sets
        under a group-level study-exchangeable construction (Dunn, Wasserman
        & Ramdas, 2023). Observed empirical target-pooled coverage may exceed
        or fall below this reference.

    Raises:
        ValueError: If the study count is not a positive integer.
    """
    n = _count(n_cal_studies, 'n_cal_studies')
    return n / (n + 1)


def split_conformal_coverage(
    test_scores: ArrayLike,
    cal_quantile: float,
    *,
    n_cal_studies: int | None = None,
    n_boot: int = 2_000,
    seed: int = 20261107,
) -> ConformalCoverageResult:
    """Measure coverage at a fixed, independently calibrated threshold.

    Args:
        test_scores: Nonempty finite vector with one score per test target.
        cal_quantile: Inclusive upper cutoff. Positive infinity covers all.
        n_cal_studies: Optional count of exchangeable calibration studies.
        n_boot: Number of target bootstrap samples.
        seed: Seed for a local NumPy random generator.

    Returns:
        Coverage and a 95% percentile interval conditional on the cutoff.
        The interval captures target variation only, excluding variation
        between studies and uncertainty in calibration.

    Raises:
        ValueError: If scores, cutoff or counts are invalid.
    """
    scores = _vector(test_scores, 'test_scores')
    if np.isnan(cal_quantile):
        raise ValueError('cal_quantile cannot be NaN')
    cap = None if n_cal_studies is None else conformal_study_cap(n_cal_studies)
    draws = _count(n_boot, 'n_boot')
    covered = scores <= cal_quantile
    n = len(scores)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    lo, hi = np.quantile(covered[idx].mean(axis=1), [0.025, 0.975])
    return ConformalCoverageResult(
        coverage=float(covered.mean()),
        lo=float(lo),
        hi=float(hi),
        n_covered=int(covered.sum()),
        n_total=n,
        finite_sample_cap=cap,
    )


def de_sign_accuracy(
    pred: ArrayLike,
    truth: ArrayLike,
    de_mask: ArrayLike,
) -> tuple[float, int]:
    """Average differential-expression sign accuracy equally across targets.

    Args:
        pred: Predictions of shape (G,) for one target or (T, G).
        truth: Observations matching pred.
        de_mask: Differential-expression mask broadcastable to pred.

    Returns:
        Mean accuracy and eligible target count, or (NaN, 0). Only masked
        finite pairs with nonzero truth count. A zero prediction is a miss.
        Targets without eligible genes are excluded from the average.

    Raises:
        ValueError: If array shapes are incompatible.
    """
    p, y, valid = _masked(pred, truth, de_mask)
    valid = np.atleast_2d(valid & (y != 0))
    totals = valid.sum(axis=1)
    eligible = totals > 0
    if not eligible.any():
        return float('nan'), 0
    hits = (valid & (np.sign(p) == np.sign(y))).sum(axis=1)
    return float(np.mean(hits[eligible] / totals[eligible])), int(eligible.sum())
