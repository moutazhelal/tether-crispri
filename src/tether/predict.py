"""High-level Tether prediction pipeline (`cpool`, `cpool-open`, `v1`, `v2`) and deterministic
<2 MB synthetic multi-study Perturb-seq smoke-test generator.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from .calibrate import (
    CalibrationResult,
    PilotCalibrationResult,
    calibrate_pilot,
    compute_sufficient_stats,
    fit_global_calibration,
    fit_nested_calibration,
)
from .corrector import CorrectorBundle, fit_corrector, predict_corrector
from .pool import (
    DEFAULT_SD_FLOOR,
    SHRINK_GRID,
    LibraryTable,
    SourceTable,
    b1a_pool,
    build_library_table,
    cpool_row,
    evidence_weights,
    gene_mask,
    shared_part,
    shrink_rms,
)
from .score import score_predictions, split_half_drf, wmse_pb_loss, wmse_pb_weights

# Frozen all-family calibration defaults (opt, a) at full registry precision from row 740 (CPOOL / A3) and row 770b (V).
MODE_DEFAULT_CALIBRATION: dict[str, tuple[int, float]] = {
    "cpool": (7, 1.2377311505521127),
    "cpool-open": (7, 1.2377311505521127),
    "v1": (7, 0.9902998026707895),
    "v2": (7, 1.327768903792506),
}


@dataclass
class PredictionResult:
    mode: str
    targets: list[str]
    genes: list[str]
    pred: np.ndarray           # (n_targets, n_genes) float64 predicted log2FC
    opt: int
    a: float
    b: float
    rho: float
    sources_used: list[str]
    defined: np.ndarray | None = None   # (n_targets, n_genes) bool union source avail (False for missing targets)
    missing_targets: list[str] = field(default_factory=list)


def _filter_sources_for_mode(
    sources: Sequence[SourceTable],
    libs: Sequence[LibraryTable],
    mode: str,
) -> tuple[list[SourceTable], list[LibraryTable]]:
    if mode == "cpool-open":
        open_srcs = [s for s in sources if s.license_tier == "open"]
        open_names = {s.name for s in open_srcs}
        open_libs = [L for L in libs if L.name in open_names]
        if not open_srcs or not open_libs:
            raise ValueError("mode='cpool-open' requires at least one source with license_tier='open'.")
        return open_srcs, open_libs
    return list(sources), list(libs)


def build_option_basis(
    sources: Sequence[SourceTable],
    libs: Sequence[LibraryTable],
    dest_basal_cpm: np.ndarray,
    targets: Sequence[str],
    gate: np.ndarray,
    mode: str = "cpool",
    corrector: CorrectorBundle | None = None,
    corrector_libs: Sequence[LibraryTable] | None = None,
    dest_avail: np.ndarray | None = None,
    shrink_grid: Sequence[tuple[float, float] | None] = SHRINK_GRID,
    exact_frozen: bool = True,
    sd_floor: float = DEFAULT_SD_FLOOR,
    allow_single_pool: bool = False,
    b1a_sources: Sequence[SourceTable] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build `(shared [T, G], option_rows [T, O, G], b1a [T, G], rho)` for calibration or prediction.

    When `mode == 'v2'`, `corrector_libs` is required by default (the 12-source base pool `Pb`),
    while `shared_part`, `rho`, and `evidence_weights` use the extended pool `libs`/`sources` (`Pa`);
    `b1a` uses the base pool (`b1a_sources` if supplied, else the base sources matching `corrector_libs`),
    matching `v2cand_core_x.py:6-9,120` and `r770b_freeze.py:354-363,466-492`.
    """
    srcs_use, libs_use = _filter_sources_for_mode(sources, libs, mode)
    corr_libs = list(corrector_libs) if corrector_libs is not None else libs_use
    if mode == "v2" and corrector_libs is None and not allow_single_pool:
        raise ValueError(
            "mode='v2' requires an explicit base-pool split via corrector_libs "
            "(12-source MLP row vs 15-source pool; pass allow_single_pool=True explicitly to override)."
        )
    if b1a_sources is not None:
        b1a_srcs = list(b1a_sources)
        if not b1a_srcs:
            raise ValueError("b1a_sources must be non-empty when explicitly supplied.")
    elif mode == "v2" and corrector_libs is not None:
        base_names = {L.name for L in corr_libs}
        src_names = {s.name for s in srcs_use}
        missing_base = sorted(base_names - src_names)
        matched_base = [s for s in srcs_use if s.name in base_names]
        if not matched_base:
            raise ValueError(
                "mode='v2' with corrector_libs matched no base SourceTable in sources "
                f"(corrector_libs names={sorted(base_names)!r}); pass b1a_sources explicitly "
                "or align corrector_libs names with sources."
            )
        if missing_base:
            raise ValueError(
                "mode='v2' with corrector_libs has unmatched base library name(s) not present in sources "
                f"(missing={missing_base!r}, corrector_libs names={sorted(base_names)!r}); "
                "pass b1a_sources explicitly or align corrector_libs names with sources."
            )
        b1a_srcs = matched_base
    else:
        b1a_srcs = srcs_use
    av_mask = None if dest_avail is None else np.asarray(dest_avail, dtype=bool)
    rho = float(np.mean([L.scale for L in libs_use]))
    n_t = len(targets)
    n_opt = len(shrink_grid)
    n_g = len(dest_basal_cpm)

    shared = np.zeros((n_t, n_g), dtype=np.float64)
    b1a = np.zeros((n_t, n_g), dtype=np.float64)
    option_rows = np.zeros((n_t, n_opt, n_g), dtype=np.float64)

    for i, t in enumerate(targets):
        shared[i] = shared_part(srcs_use, t)
        b1a[i] = b1a_pool(b1a_srcs, t)
        if mode in ("v1", "v2"):
            if corrector is None:
                raise ValueError(f"mode={mode!r} requires a fitted CorrectorBundle.")
            base_row = predict_corrector(corrector, corr_libs, dest_basal_cpm, t, gate)
            if av_mask is not None:
                base_row = base_row * av_mask
        else:
            base_row = cpool_row(libs_use, t)

        for oi, opt in enumerate(shrink_grid):
            if opt is None:
                rr = base_row
            else:
                w = evidence_weights(
                    libs_use,
                    t,
                    kappa=opt[0],
                    w0=opt[1],
                    exact_frozen=exact_frozen,
                    sd_floor=sd_floor,
                )
                rr = shrink_rms(base_row, w)
            option_rows[i, oi] = rho * rr

    return shared, option_rows, b1a, rho


def predict_context(
    sources: Sequence[SourceTable],
    libs: Sequence[LibraryTable],
    dest_basal_cpm: np.ndarray,
    targets: Sequence[str],
    genes: Sequence[str],
    gate: np.ndarray,
    mode: str = "cpool",
    corrector: CorrectorBundle | None = None,
    corrector_libs: Sequence[LibraryTable] | None = None,
    dest_avail: np.ndarray | None = None,
    opt: int | None = None,
    a: float | None = None,
    b: float = 1.0,
    exact_frozen: bool = True,
    sd_floor: float = DEFAULT_SD_FLOOR,
    allow_single_pool: bool = False,
) -> PredictionResult:
    """Predict pseudobulk log2FC responses for an unperturbed destination context.

    Supported modes:
      - `cpool`: calibrated Stouffer-z^2 shrunk empirical-Bayes pool over all provided sources.
      - `cpool-open`: same CPOOL operator restricted strictly to `license_tier == "open"` sources.
      - `v1`: Tether-v1 (A3) bounded pointwise MLP residual corrector + Stouffer-z^2 shrinkage.
      - `v2`: Tether-v2 (V) bounded pointwise MLP residual corrector on `corrector_libs` (required by
        default to enforce V's 12-vs-15 pool split; pass `allow_single_pool=True` explicitly to override)
        + Stouffer-z^2 shrinkage + scalar calibration over the full `sources`/`libs` pool.
    """
    if mode not in MODE_DEFAULT_CALIBRATION:
        raise ValueError(f"Unsupported mode {mode!r}; choose 'cpool', 'cpool-open', 'v1', or 'v2'.")
    default_opt, default_a = MODE_DEFAULT_CALIBRATION[mode]
    opt_val = default_opt if opt is None else int(opt)
    a_val = default_a if a is None else float(a)
    srcs_use, libs_use = _filter_sources_for_mode(sources, libs, mode)
    corr_libs = list(corrector_libs) if corrector_libs is not None else libs_use
    if mode == "v2" and corrector_libs is None and not allow_single_pool:
        raise ValueError(
            "mode='v2' requires an explicit base-pool split via corrector_libs "
            "(12-source MLP row vs 15-source pool; pass allow_single_pool=True explicitly to override)."
        )
    av_mask = None if dest_avail is None else np.asarray(dest_avail, dtype=bool)
    rho = float(np.mean([L.scale for L in libs_use]))
    shrink_opt = SHRINK_GRID[opt_val]
    n_t = len(targets)
    n_g = len(genes)
    pred = np.zeros((n_t, n_g), dtype=np.float64)
    defined = np.zeros((n_t, n_g), dtype=bool)
    missing_targets: list[str] = []

    for i, t in enumerate(targets):
        have = [s for s in srcs_use if t in s.idx]
        if not have:
            missing_targets.append(t)
            continue
        defined[i] = np.logical_or.reduce([s.avail for s in have])
        sh = shared_part(srcs_use, t)
        if mode in ("v1", "v2"):
            if corrector is None:
                raise ValueError(f"mode={mode!r} requires a fitted CorrectorBundle.")
            base_row = predict_corrector(corrector, corr_libs, dest_basal_cpm, t, gate)
            if av_mask is not None:
                base_row = base_row * av_mask
        else:
            base_row = cpool_row(libs_use, t)

        if shrink_opt is None:
            rr = base_row
        else:
            w = evidence_weights(
                libs_use,
                t,
                kappa=shrink_opt[0],
                w0=shrink_opt[1],
                exact_frozen=exact_frozen,
                sd_floor=sd_floor,
            )
            rr = shrink_rms(base_row, w)
        pred[i] = b * sh + a_val * rho * rr

    return PredictionResult(
        mode=mode,
        targets=list(targets),
        genes=list(genes),
        pred=pred,
        opt=opt_val,
        a=a_val,
        b=float(b),
        rho=rho,
        sources_used=[s.name for s in srcs_use],
        defined=defined,
        missing_targets=missing_targets,
    )


def make_synthetic_benchmark(
    n_studies: int = 4,
    n_targets: int = 16,
    n_genes: int = 120,
    seed: int = 20261205,
) -> dict:
    """Create a deterministic <2 MB in-memory multi-study CRISPRi Perturb-seq benchmark fixture."""
    rng = np.random.default_rng(seed)
    genes = [f"G{j:04d}" for j in range(n_genes)]
    targets = genes[:n_targets]

    # True latent perturbation programs: sparse strong signal + shared background drift.
    true_signal = np.zeros((n_targets, n_genes), dtype=np.float64)
    for i in range(n_targets):
        active = rng.choice(n_genes, size=max(10, n_genes // 8), replace=False)
        true_signal[i, active] = rng.normal(0.0, 0.9, size=len(active))
        true_signal[i, i] = -1.6  # strong on-target knockdown (excluded from G(c, t))
    shared_bg = rng.normal(0.0, 0.15, size=n_genes)

    # Distinct study amplitudes (with held-out STUDY_1 near the corpus median) and noise scales.
    study_scales = np.array([1.05, 0.85, 1.05, 1.25], dtype=np.float64) if n_studies == 4 else np.linspace(0.85, 1.25, n_studies)
    noise_scales = np.linspace(0.24, 0.36, n_studies)
    sources: list[SourceTable] = []
    halves: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for s_idx in range(n_studies):
        name = f"STUDY_{s_idx + 1}"
        # Make last study academic-nc-sa to exercise --mode cpool-open filtering.
        tier = "academic-nc-sa" if s_idx == n_studies - 1 else "open"
        basal = np.exp(rng.uniform(np.log(6.0), np.log(250.0), size=n_genes))
        avail = np.ones(n_genes, dtype=bool)
        # Drop 4 genes in one source to exercise partial availability masks.
        if s_idx == 1:
            avail[-4:] = False
        n_cells = rng.integers(80, 280, size=n_targets).astype(np.float64)

        mean_delta = study_scales[s_idx] * true_signal + shared_bg[None, :]
        noise_a = rng.normal(0.0, noise_scales[s_idx], size=(n_targets, n_genes))
        noise_b = rng.normal(0.0, noise_scales[s_idx], size=(n_targets, n_genes))
        half_a = (mean_delta + noise_a) * avail[None, :]
        half_b = (mean_delta + noise_b) * avail[None, :]
        full = 0.5 * (half_a + half_b)
        halves[name] = (half_a, half_b)

        sources.append(
            SourceTable(
                name=name,
                study=name,
                targets=targets,
                delta_raw=full.astype(np.float32),
                n_cells=n_cells,
                basal_cpm=basal,
                avail=avail,
                license_tier=tier,
            )
        )

    gate = np.ones(n_genes, dtype=bool)
    gate[-2:] = False
    return {
        "genes": genes,
        "targets": targets,
        "gate": gate,
        "sources": sources,
        "halves": halves,
    }


def run_synthetic_smoke(
    n_studies: int = 4,
    n_targets: int = 16,
    n_genes: int = 120,
    seed: int = 20261205,
) -> dict:
    """Run full CPU smoke pipeline: stage_a -> fit -> calibrate -> predict (cpool, cpool-open, v2)
    -> calibrate-pilot -> score (WMSE-pb, MSE, NMAE, Direction REACH@90%, split-half DRF) -> sd-floor warning.
    """
    t0 = time.perf_counter()
    bench = make_synthetic_benchmark(n_studies=n_studies, n_targets=n_targets, n_genes=n_genes, seed=seed)
    genes = bench["genes"]
    targets = bench["targets"]
    gate = bench["gate"]
    sources: list[SourceTable] = bench["sources"]
    gpos = {g: i for i, g in enumerate(genes)}

    # Hold out STUDY_1 as unperturbed destination; use STUDY_2..4 as training/source pool.
    dest = sources[0]
    train_srcs = sources[1:]
    train_libs = [build_library_table(s, gate=gate, shrink=True, exact_frozen=True) for s in train_srcs]

    # Step 1 (Stage A): evaluation masks & split-half DRF on held-out destination
    Gm_dest = np.stack([gene_mask(dest.avail, dest.basal_cpm, train_srcs, t, gpos) for t in targets])
    half_a, half_b = bench["halves"][dest.name]
    drf_report = split_half_drf(half_a, half_b, Gm_dest)

    # Step 2 (Fit): bounded 11 -> 64 -> 64 -> 2 MLP corrector (WMSE-pb + exclude-own)
    corrector = fit_corrector(
        train_libs=train_libs,
        gate=gate,
        genes=genes,
        train_loss="wmse",
        exclude_own=True,
        gain_band=0.25,
        resid_cap=0.10,
        epochs=6,
        lr=2e-3,
        batch_size=16,
        train_perts=n_targets,
        seed=0,
        device="cpu",
    )

    # Step 3 (Calibrate): nested out-of-study matched (1 / L_B1a) (opt, a) over training studies
    study_abc: dict[str, np.ndarray] = {}
    study_b1a: dict[str, float] = {}
    for s_src in train_srcs:
        other_srcs = [x for x in train_srcs if x.study != s_src.study]
        other_libs = [L for L in train_libs if L.study != s_src.study]
        Gm_s = np.stack([gene_mask(s_src.avail, s_src.basal_cpm, other_srcs, t, gpos) for t in targets])
        Y_s = s_src.delta_raw.astype(np.float64)
        W_s = wmse_pb_weights(Y_s, Gm_s)
        sh_s, opt_rows_s, b1a_s, _rho_s = build_option_basis(
            other_srcs, other_libs, s_src.basal_cpm, targets, gate, mode="v2", corrector=corrector, allow_single_pool=True
        )
        Xw_s, _Xp_s = compute_sufficient_stats(Y_s, Gm_s, W_s, sh_s, opt_rows_s)
        study_abc[s_src.study] = Xw_s[:, :, :3].mean(axis=0)
        study_b1a[s_src.study] = float(
            np.mean([wmse_pb_loss(b1a_s[j], Y_s[j], Gm_s[j], W_s[j]) for j in range(len(targets))])
        )
    _nested_cal = fit_nested_calibration(study_abc, b1a_family_loss=study_b1a, objective="matched")
    global_cal = fit_global_calibration(study_abc, b1a_family_loss=study_b1a, objective="matched")

    # Step 4 (Predict): cpool, cpool-open, and v2 on held-out destination
    b1a_pred = np.stack([b1a_pool(train_srcs, t) for t in targets])
    pred_cpool = predict_context(
        train_srcs, train_libs, dest.basal_cpm, targets, genes, gate,
        mode="cpool", opt=global_cal.opt, a=global_cal.a, exact_frozen=True,
    )
    pred_open = predict_context(
        train_srcs, train_libs, dest.basal_cpm, targets, genes, gate,
        mode="cpool-open", opt=global_cal.opt, a=global_cal.a, exact_frozen=True,
    )
    pred_v2 = predict_context(
        train_srcs, train_libs, dest.basal_cpm, targets, genes, gate,
        mode="v2", corrector=corrector, opt=global_cal.opt, a=global_cal.a, exact_frozen=True, allow_single_pool=True,
    )

    # Step 5 (Row 818 Pilot Calibration on 10 measured pilot targets, scored on remaining 6)
    Y_dest = dest.delta_raw.astype(np.float64)
    sh_d, opt_rows_d, b1a_d, _ = build_option_basis(
        train_srcs, train_libs, dest.basal_cpm, targets, gate, mode="v2", corrector=corrector, allow_single_pool=True
    )
    pilot_idx = np.arange(10)
    eval_idx = np.arange(10, n_targets)
    pilot_cal: PilotCalibrationResult = calibrate_pilot(
        Y_pilot=Y_dest[pilot_idx],
        G_pilot=Gm_dest[pilot_idx],
        shared_pilot=sh_d[pilot_idx],
        option_rows_pilot=opt_rows_d[pilot_idx],
        b1a_pilot=b1a_d[pilot_idx],
        ref_opt_a=(global_cal.opt, global_cal.a),
        two_scalar=False,
        r6_guard=True,
    )
    pilot_pred_eval = pilot_cal.b * sh_d[eval_idx] + pilot_cal.a * opt_rows_d[eval_idx, pilot_cal.opt]

    # Step 6 (Score): full metrics on destination
    scores = {
        "cpool": score_predictions(pred_cpool.pred, Y_dest, Gm_dest, baseline_preds=b1a_pred),
        "cpool_open": score_predictions(pred_open.pred, Y_dest, Gm_dest, baseline_preds=b1a_pred),
        "v2": score_predictions(pred_v2.pred, Y_dest, Gm_dest, baseline_preds=b1a_pred),
        "pilot_r6_heldout": score_predictions(
            pilot_pred_eval, Y_dest[eval_idx], Gm_dest[eval_idx], baseline_preds=b1a_pred[eval_idx]
        ),
    }

    # Step 7 (Numerical stability sd-floor warning guard on degenerate constant-column external table)
    bad_src = SourceTable(
        name="DEGEN_USER_SRC",
        study="DEGEN",
        targets=targets,
        delta_raw=np.zeros((n_targets, n_genes), dtype=np.float32),
        n_cells=np.full(n_targets, 100.0),
        basal_cpm=dest.basal_cpm.copy(),
        avail=np.ones(n_genes, dtype=bool),
    )
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        bad_lib = build_library_table(bad_src, gate=gate, shrink=False, exact_frozen=False, sd_floor=DEFAULT_SD_FLOOR)
        _w_check = evidence_weights([bad_lib], targets[0], exact_frozen=False, sd_floor=DEFAULT_SD_FLOOR)
    sd_floor_warned = any("MAD-based SD" in str(w.message) for w in caught_warnings)

    wall_sec = time.perf_counter() - t0
    return {
        "wall_sec": round(wall_sec, 3),
        "n_studies": n_studies,
        "n_targets": n_targets,
        "n_genes": n_genes,
        "param_count": sum(p.numel() for p in corrector.model.parameters()),
        "cpool_sources": pred_cpool.sources_used,
        "cpool_open_sources": pred_open.sources_used,
        "calibration": {"opt": global_cal.opt, "a": round(global_cal.a, 6)},
        "pilot_r6_calibration": {
            "opt": pilot_cal.opt,
            "a": round(pilot_cal.a, 6),
            "b": round(pilot_cal.b, 6),
            "fallback": pilot_cal.fallback,
            "binding": pilot_cal.binding,
        },
        "split_half_drf_wmse_median": round(drf_report["wmse_pb"]["median_drf"], 4),
        "split_half_drf_calibrated": drf_report["wmse_pb"]["calibrated"],
        "scores_summary": {
            k: {
                "wmse_pb": round(v["wmse_pb"], 6),
                "mse": round(v["mse"], 6),
                "nmae": round(v["nmae"], 4),
                "direction_reach_90": round(v["direction_reach_90"], 4),
                "d_rel_wmse_pb": round(v["d_rel_wmse_pb"], 4),
            }
            for k, v in scores.items()
        },
        "sd_floor_warned": sd_floor_warned,
        "sd_floor_min_sd": float(bad_lib.sd.min()),
    }
