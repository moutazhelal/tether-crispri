"""Run a CPU-only synthetic benchmark with python3 examples/run_toy_benchmark.py.

Uses the local source tree and the package's installed dependencies. No data
files, downloads or pretrained checkpoints are required. The small training
budget targets a runtime below ten seconds, dependent on the environment.

Four studies provide training and model calibration, five separate studies
provide illustrative conformal calibration, and one study provides evaluation.
The synthetic generator varies study noise and amplitude by design. Coverage
is descriptive and does not establish exchangeability or a coverage guarantee.
"""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

# Permit direct execution from an uninstalled source checkout.
if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from tether import (
    CorrectorBundle,
    LibraryTable,
    SourceTable,
    b1a_pool,
    build_library_table,
    fit_corrector,
    fit_global_calibration,
    gene_mask,
    make_synthetic_benchmark,
    predict_context,
    score_predictions,
    wmse_pb_weights,
)
from tether.calibrate import compute_sufficient_stats
from tether.diagnostics import (
    conformal_study_cap,
    de_sign_accuracy,
    evaluate_metric_agreement,
    oracle_amplitude_slope,
    paired_target_bootstrap,
    split_conformal_coverage,
)
from tether.predict import build_option_basis


def main() -> None:
    """Compare MeanPool (equal-weight mean), CPOOL (calibrated shrinkage pooling), and
    Tether-v1 (CPOOL + cosine-loss bounded MLP residual) on one unseen synthetic study
    using response-weighted pseudobulk MSE (WMSE-pb) and plain MSE.
    """
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    bench = make_synthetic_benchmark(
        n_studies=10,
        n_targets=16,
        n_genes=80,
        seed=20261205,
    )
    genes, targets, gate = bench['genes'], bench['targets'], bench['gate']
    positions = {gene: j for j, gene in enumerate(genes)}
    rng = np.random.default_rng(20261107)
    studies = [bench['sources'][i] for i in rng.permutation(10)]
    test, train, calibration = studies[0], studies[1:5], studies[5:]
    libs = [
        build_library_table(s, gate=gate, shrink=True, exact_frozen=True)
        for s in train
    ]

    def masks(dest: SourceTable, pool: list[SourceTable]) -> np.ndarray:
        """Construct the package evaluation mask for each target."""
        return np.stack([
            gene_mask(dest.avail, dest.basal_cpm, pool, t, positions)
            for t in targets
        ])

    def fit(pool_libs: list[LibraryTable]) -> CorrectorBundle:
        """Fit a small deterministic CPU corrector on the supplied pool."""
        return fit_corrector(
            train_libs=pool_libs,
            gate=gate,
            genes=genes,
            train_loss='cos',
            exclude_own=False,
            gain_band=0.25,
            resid_cap=0.10,
            epochs=2,
            lr=2e-3,
            batch_size=16,
            train_perts=len(targets),
            seed=0,
            device='cpu',
        )

    # Estimate each mode's shrinkage and scale from training studies alone.
    # Refit the corrector within each fold to exclude its validation study.
    modes = {'CPOOL': 'cpool', 'Tether-v1': 'v1'}
    stats: dict[str, dict[str, np.ndarray]] = {name: {} for name in modes}
    baseline_losses: dict[str, float] = {}
    for val in train:
        pool = [s for s in train if s.study != val.study]
        pool_libs = [lib for lib in libs if lib.study != val.study]
        fold_model = fit(pool_libs)
        y = val.delta_raw.astype(np.float64)
        mask = masks(val, pool)
        weights = wmse_pb_weights(y, mask)
        for name, mode in modes.items():
            shared, options, base, _ = build_option_basis(
                pool,
                pool_libs,
                val.basal_cpm,
                targets,
                gate,
                mode=mode,
                corrector=fold_model if mode == 'v1' else None,
                dest_avail=val.avail,
            )
            weighted, _ = compute_sufficient_stats(y, mask, weights, shared, options)
            stats[name][val.study] = weighted[:, :, :3].mean(axis=0)
            if mode == 'cpool':
                baseline_losses[val.study] = score_predictions(base, y, mask)['wmse_pb']

    params = {
        name: fit_global_calibration(
            values,
            b1a_family_loss=baseline_losses,
            objective='matched',
        )
        for name, values in stats.items()
    }
    model = fit(libs)

    def predict(dest: SourceTable, rows: list[str]) -> dict[str, np.ndarray]:
        """Predict all three arms using only target cell type control information."""
        outputs = {'MeanPool': np.stack([b1a_pool(train, t) for t in rows])}
        for name, mode in modes.items():
            cal = params[name]
            outputs[name] = predict_context(
                train,
                libs,
                dest.basal_cpm,
                rows,
                genes,
                gate,
                mode=mode,
                corrector=model if mode == 'v1' else None,
                dest_avail=dest.avail,
                opt=cal.opt,
                a=cal.a,
            ).pred
        return outputs

    # Draw one target per unused calibration study, shared by all arms.
    # With five calibration studies the fourth order statistic gives rank 4/6.
    cal_scores: dict[str, list[float]] = {name: [] for name in ['MeanPool', *modes]}
    for study in calibration:
        i = int(rng.integers(len(targets)))
        valid = masks(study, train)[i]
        for name, pred in predict(study, [targets[i]]).items():
            error = pred[0, valid] - study.delta_raw[i, valid]
            cal_scores[name].append(float(np.sqrt(np.mean(error ** 2))))

    # Prediction precedes access to the held-out response matrix.
    outputs = predict(test, targets)
    truth = test.delta_raw.astype(np.float64)
    mask = masks(test, train)
    # The synthetic generator has no formal differential-expression calls.
    large = mask & (np.abs(truth) >= 0.5)
    scores = {
        name: score_predictions(pred, truth, mask)
        for name, pred in outputs.items()
    }
    ref = scores['MeanPool']['per_target']

    print(f'Synthetic CRISPRi | {test.name} | {len(targets)} targets | {len(genes)} genes')
    print(f'{len(train)} training studies | {len(calibration)} calibration studies | CPU')
    print()
    print('Gains relative to MeanPool. Intervals resample targets within the test study.')
    print('Arm          WMSE-pb       MSE    WMSE gain [95% CI]       MSE gain   Verdict       Metrics')
    print('-' * 105)
    for name, score in scores.items():
        w, m = score['wmse_pb'], score['mse']
        prefix = f'{name:<10} {w:9.5f} {m:9.5f}'
        if name == 'MeanPool':
            print(f'{prefix}    reference')
            continue
        per = score['per_target']
        gain = paired_target_bootstrap(
            per['wmse_pb'], ref['wmse_pb'], bonferroni_m=len(modes)
        )
        plain_gain = paired_target_bootstrap(per['mse'], ref['mse'])
        agreement = evaluate_metric_agreement(gain.d_rel, plain_gain.d_rel)
        interval = f'{gain.d_rel:+7.1%} [{gain.lo:+7.1%}, {gain.hi:+7.1%}]'
        print(
            f'{prefix}  {interval} {plain_gain.d_rel:+9.1%}   '
            f'{gain.verdict:<13} {agreement.status}'
        )
        if gain.bonferroni_disagrees:
            print('  Support changes after adjusting for the two WMSE contrasts.')
        if agreement.disagrees:
            print(f'  {agreement.note}')

    print()
    print('Arm         Slope   Sign accuracy (targets)    RMSE cutoff    Coverage [95% CI]')
    print('-' * 83)
    for name, pred in outputs.items():
        slope = oracle_amplitude_slope(pred, truth, mask)
        accuracy, count = de_sign_accuracy(pred, truth, large)
        cutoff = sorted(cal_scores[name])[3]
        rmse = np.sqrt(scores[name]['per_target']['mse'])
        cov = split_conformal_coverage(rmse, cutoff, n_cal_studies=len(calibration))
        print(
            f'{name:<10} {slope:6.3f} {accuracy:10.1%} ({count:2d})'
            f' {cutoff:19.4f}    {cov.coverage:6.1%} [{cov.lo:6.1%}, {cov.hi:6.1%}]'
        )

    cap = conformal_study_cap(len(calibration))
    print()
    print('Retrospective slope uses test truth for diagnosis only.')
    print('Sign accuracy uses |observed log2FC| >= 0.5 as a synthetic large-effect proxy.')
    print(f'Coverage uses rank 4/6 with five calibration studies. Dunn et al. finite-rank reference {cap:.2%}.')
    print('Coverage is descriptive because study noise and amplitude vary by design.')
    print(f'CPU pipeline elapsed {perf_counter() - start:.2f} s')


if __name__ == '__main__':
    main()
