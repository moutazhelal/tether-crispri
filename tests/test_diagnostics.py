"""Deterministic pytest regression tests for target-level diagnostics."""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose, assert_raises

from tether.diagnostics import (
    conformal_study_cap,
    de_sign_accuracy,
    evaluate_metric_agreement,
    oracle_amplitude_slope,
    paired_target_bootstrap,
    split_conformal_coverage,
)


def test_paired_percentiles_and_three_comparison_correction() -> None:
    arm = np.arange(1.0, 21.0)
    ref = 10 + arm / 2
    result = paired_target_bootstrap(arm, ref, bonferroni_m=3, practical_margin=0.2)
    assert result == paired_target_bootstrap(
        arm,
        ref,
        n_resamples=10_000,
        seed=20261107,
        bonferroni_m=3,
        practical_margin=0.2,
    )
    assert result.n_targets == 20
    assert result.n_valid == 10_000
    assert result.d_rel == 1 - arm.mean() / ref.mean()
    assert not np.isclose(result.d_rel, np.mean(1 - arm / ref))

    idx = np.random.default_rng(20261107).integers(20, size=(10_000, 20))
    gains = 1 - arm[idx].sum(axis=1) / ref[idx].sum(axis=1)

    # A central 98.333...% interval has probability 1/120 in each tail.
    expected = np.quantile(gains, [0.025, 0.975, 1 / 120, 119 / 120])
    assert_allclose([result.lo, result.hi, result.lo_bonf, result.hi_bonf], expected)
    assert result.lo_bonf < 0.2 < result.lo
    assert result.hi_bonf >= result.hi
    assert result.verdict == 'Supported'
    assert result.bonferroni_disagrees is True


def test_strict_verdict_boundaries_and_single_comparison() -> None:
    cases = [
        (0.5, 'Supported'),
        (0.75, 'Inconclusive'),
        (1.0, 'Inconclusive'),
        (1.25, 'Refuted'),
    ]
    for loss, verdict in cases:
        result = paired_target_bootstrap([loss], [1], practical_margin=0.25)
        assert result.lo == result.hi == result.lo_bonf == result.hi_bonf == 1 - loss
        assert result.verdict == verdict
        assert result.bonferroni_disagrees is False


def test_nonpositive_draws_are_excluded_before_division() -> None:
    ref = np.array([-1.0, 0.0, 4.0])
    idx = np.random.default_rng(91).integers(3, size=(500, 3))
    with np.errstate(divide='raise', invalid='raise'):
        result = paired_target_bootstrap(ref / 2, ref, n_resamples=500, seed=91)
        # Seed 11 selects the zero-reference target twice in the only draw.
        empty = paired_target_bootstrap([1, 1], [0, 2], n_resamples=1, seed=11)
    assert result.n_valid == np.count_nonzero(ref[idx].sum(axis=1) > 0)
    assert 0 < result.n_valid < 500
    assert result.lo == result.hi == 0.5
    assert empty.n_valid == 0 and empty.d_rel == 0
    assert np.isnan([empty.lo, empty.hi, empty.lo_bonf, empty.hi_bonf]).all()
    assert empty.verdict == 'Inconclusive'
    assert empty.bonferroni_disagrees is False


def test_invalid_contrasts() -> None:
    invalid_pairs = [
        ([], []),
        ([1], [1, 2]),
        ([1], [0]),
        ([1], [-1]),
        ([np.nan], [1]),
        ([1], [np.inf]),
        ([[1]], [[2]]),
    ]
    for arm, ref in invalid_pairs:
        with assert_raises(ValueError):
            paired_target_bootstrap(arm, ref)
    invalid_options = [
        {'alpha': 0},
        {'alpha': 1},
        {'n_resamples': 0},
        {'bonferroni_m': 0},
        {'bonferroni_m': 1.5},
        {'practical_margin': np.nan},
        {'practical_margin': -0.1},
    ]
    for kwargs in invalid_options:
        with assert_raises(ValueError):
            paired_target_bootstrap([1], [2], **kwargs)


def test_metric_agreement() -> None:
    for gains in [(-0.0381, 0.1888), (0.1888, -0.0381)]:
        result = evaluate_metric_agreement(*gains)
        assert result.disagrees is True
        assert result.status == 'Out (metric disagreement)'
        assert 'do not support a uniform gain across measured genes' in result.note
    for gains in [(1, 2), (-1, -2), (0, -1), (1, 0), (0, 0)]:
        result = evaluate_metric_agreement(*gains)
        assert result.disagrees is False
        assert result.status == 'Concordant'
    with assert_raises(ValueError):
        evaluate_metric_agreement(np.nan, 0.1)
    with assert_raises(ValueError):
        evaluate_metric_agreement(0.1, np.inf)


def test_signed_oracle_and_weighted_pooled_slope() -> None:
    y = np.array([[2, -4, 8], [-6, 2, 4]])
    mask = np.array([True, True, False])
    assert oracle_amplitude_slope(y / 2, y, mask) == 2.0
    assert oracle_amplitude_slope(4 * y, y, mask) == 0.25
    assert oracle_amplitude_slope(-2 * y[0], y[0], mask) == -0.5

    p = [[1, 2, 99], [3, np.nan, 1]]
    truth = [[2, 1, 100], [4, 8, np.inf]]
    # The pooled numerator is 4 + 2 + 24 and denominator is 2 + 4 + 18.
    assert oracle_amplitude_slope(p, truth, mask, [2, 1, 3]) == 30 / 24
    assert oracle_amplitude_slope([1, 2, 3], [4, np.inf, 9], True, [1, 1, np.nan]) == 4
    full_weights = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert oracle_amplitude_slope(y / 2, y, mask, full_weights) == 2.0


def test_undefined_slope_and_invalid_shapes() -> None:
    assert np.isnan(oracle_amplitude_slope([], [], []))
    assert np.isnan(oracle_amplitude_slope([0], [1], [True]))
    assert np.isnan(oracle_amplitude_slope([1], [1], [False]))
    assert np.isnan(oracle_amplitude_slope([1], [1], [True], [0]))
    assert np.isnan(oracle_amplitude_slope([np.nan], [1], [True]))
    for fn in (oracle_amplitude_slope, de_sign_accuracy):
        with assert_raises(ValueError):
            fn([1, 2], [1], True)
        with assert_raises(ValueError):
            fn([[[1]]], [[[1]]], True)
        with assert_raises(ValueError):
            fn([1, 2], [1, 2], [True, False, True])
    with assert_raises(ValueError):
        oracle_amplitude_slope([1, 2], [1, 2], True, [1, 2, 3])


def test_study_cap() -> None:
    assert conformal_study_cap(5) == 5 / 6
    assert conformal_study_cap(1) == 0.5
    assert conformal_study_cap(np.int64(9)) == 0.9
    for n in (0, -1, 1.5, True):
        with assert_raises(ValueError):
            conformal_study_cap(n)


def test_coverage_includes_ties_and_resamples_targets() -> None:
    scores = np.arange(20)
    result = split_conformal_coverage(scores, 11, n_cal_studies=5)
    assert result == split_conformal_coverage(
        scores, 11, n_cal_studies=5, n_boot=2_000, seed=20261107
    )
    assert (result.n_covered, result.n_total) == (12, 20)
    assert result.coverage == 0.6
    assert result.finite_sample_cap == 5 / 6
    idx = np.random.default_rng(20261107).integers(20, size=(2_000, 20))
    rates = (scores[idx] <= 11).mean(axis=1)
    assert_allclose([result.lo, result.hi], np.percentile(rates, [2.5, 97.5]))


def test_coverage_extremes_and_invalid_inputs() -> None:
    all_in = split_conformal_coverage([1, 2], np.inf, n_cal_studies=1)
    assert all_in.lo == all_in.hi == all_in.coverage == 1
    assert all_in.finite_sample_cap == 0.5
    none = split_conformal_coverage([1], 0)
    assert none.lo == none.hi == none.coverage == 0
    assert none.finite_sample_cap is None
    for scores in ([], [np.nan], [np.inf], [[1]]):
        with assert_raises(ValueError):
            split_conformal_coverage(scores, 1)
    with assert_raises(ValueError):
        split_conformal_coverage([1], np.nan)
    with assert_raises(ValueError):
        split_conformal_coverage([1], 1, n_boot=0)
    with assert_raises(ValueError):
        split_conformal_coverage([1], 1, n_cal_studies=0)


def test_sign_accuracy_weights_targets_equally_and_penalizes_zero() -> None:
    p = [[1, 0, -1, 1], [-1, np.nan, 1, 0], [np.inf, 1, 0, 1]]
    y = [[2, 3, -2, -1], [1, 2, 0, 1], [1, np.nan, 0, 1]]
    accuracy, n = de_sign_accuracy(p, y, [True, True, True, False])
    assert n == 2
    assert accuracy == (2 / 3 + 0) / 2
    assert de_sign_accuracy([0, -1], [1, -2], [True, True]) == (0.5, 1)
    assert de_sign_accuracy([[1], [0]], [[1], [2]], [[True], [False]]) == (1, 1)
    assert de_sign_accuracy([0, 0], [1, -1], True) == (0.0, 1)
    for pred, truth, mask in [([], [], []), ([1], [0], True), ([1], [1], False)]:
        accuracy, n = de_sign_accuracy(pred, truth, mask)
        assert np.isnan(accuracy) and n == 0
