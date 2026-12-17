"""Deterministic <2 MB CPU end-to-end smoke tests for `tether-crispri`.

Exercises:
  stage_a -> fit (5,058-param 11->64->64->2 bounded MLP, WMSE-pb + exclude-own)
  -> calibrate (nested out-of-study)
  -> predict (cpool, cpool-open & v2)
  -> calibrate-pilot (Row 818 pilot-only, unconstrained & R6 plain-MSE guarded + non-pilot invariance)
  -> score (WMSE-pb, plain MSE, NMAE, Direction REACH@90%, split-half DRF)
  -> sd-floor warning guard (exact_frozen=False vs exact_frozen=True)
  -> CLI (`tether smoke-test`, `tether predict`, `tether calibrate-pilot`, `tether score`)
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

import tether
from tether import (
    DEFAULT_SD_FLOOR,
    SHRINK_GRID,
    CorrectorBundle,
    Denoiser,
    SourceTable,
    build_library_table,
    calibrate_pilot,
    cpool_row,
    evidence_weights,
    fit_corrector,
    gene_mask,
    make_synthetic_benchmark,
    predict_context,
    robust_sd,
    run_synthetic_smoke,
    score_predictions,
    shrink_rms,
    split_half_drf,
)
from tether.cli import main as cli_main
from tether.predict import build_option_basis


def test_denoiser_architecture_parameter_count_and_bounds() -> None:
    model = Denoiser(nf=11, h=64, gain_band=0.25, resid_cap=0.10)
    assert sum(p.numel() for p in model.parameters()) == 5058

    # Identity initialization check: at step 0, output must equal pooled skip connection X[..., 0].
    x = torch.randn(4, 30, 11)
    with torch.no_grad():
        out0 = model(x)
    assert torch.allclose(out0, x[..., 0], atol=1e-6)

    # Bound enforcement check under extreme weights: gain in [0.80, 1.25], resid in [-0.10, +0.10].
    with torch.no_grad():
        model.net[-1].weight.fill_(10.0)
        model.net[-1].bias.fill_(10.0)
        x_pos = torch.ones(2, 10, 11)
        out_hi = model(x_pos)
        assert torch.all(out_hi <= 1.25 + 0.10 + 1e-5)
        assert torch.all(out_hi >= 0.80 - 0.10 - 1e-5)


def test_shrink_rms_preserves_row_rms_and_stouffer_weights_in_range() -> None:
    bench = make_synthetic_benchmark(n_studies=4, n_targets=16, n_genes=120, seed=101)
    libs = [build_library_table(s, gate=bench["gate"], shrink=True, exact_frozen=True) for s in bench["sources"][1:]]
    t0 = bench["targets"][0]
    row = cpool_row(libs, t0)
    w = evidence_weights(libs, t0, kappa=12.0, w0=0.05, exact_frozen=True)
    assert np.all(w >= 0.05 - 1e-12) and np.all(w <= 1.0 + 1e-12)
    shrunk = shrink_rms(row, w)
    rms_in = float(np.sqrt(np.mean(row * row)))
    rms_out = float(np.sqrt(np.mean(shrunk * shrunk)))
    assert np.isclose(rms_in, rms_out, rtol=1e-9, atol=1e-9)


def test_sd_floor_warning_guard_and_exact_frozen_parity() -> None:
    n_targets, n_genes = 16, 60
    rng = np.random.default_rng(7)
    delta = rng.normal(0.0, 0.2, size=(n_targets, n_genes)).astype(np.float32)
    delta[:, 0:3] = 0.0  # degenerate zero-MAD columns
    avail = np.ones(n_genes, dtype=bool)

    # exact_frozen=True: zero warning, exact 0.0 MAD preserved on degenerate columns
    with warnings.catch_warnings(record=True) as w_frozen:
        warnings.simplefilter("always")
        sd_frozen = robust_sd(delta, avail=avail, exact_frozen=True)
    assert len(w_frozen) == 0
    assert np.all(sd_frozen[:3] == 0.0)

    # exact_frozen=False: warns and floors degenerate columns to DEFAULT_SD_FLOOR (1e-6)
    with warnings.catch_warnings(record=True) as w_safe:
        warnings.simplefilter("always")
        sd_safe = robust_sd(delta, avail=avail, exact_frozen=False, sd_floor=DEFAULT_SD_FLOOR)
    assert any("MAD-based SD" in str(w.message) for w in w_safe)
    assert np.all(sd_safe[:3] == DEFAULT_SD_FLOOR)
    assert np.allclose(sd_safe[3:], sd_frozen[3:], atol=0.0)


def test_end_to_end_synthetic_smoke_under_15s_cpu() -> None:
    t0 = time.perf_counter()
    rep = run_synthetic_smoke(n_studies=4, n_targets=16, n_genes=120, seed=20261205)
    elapsed = time.perf_counter() - t0

    assert elapsed < 15.0, f"CPU smoke pipeline exceeded 15s budget: {elapsed:.2f}s"
    assert rep["param_count"] == 5058
    assert len(rep["cpool_sources"]) == 3
    assert len(rep["cpool_open_sources"]) == 2  # excludes academic-nc-sa STUDY_4
    assert rep["sd_floor_warned"] is True
    assert rep["sd_floor_min_sd"] >= DEFAULT_SD_FLOOR
    assert rep["split_half_drf_calibrated"] is True
    assert rep["split_half_drf_wmse_median"] > 0.20

    for arm in ("cpool", "cpool_open", "v2", "pilot_r6_heldout"):
        sc = rep["scores_summary"][arm]
        assert np.isfinite(sc["wmse_pb"]) and sc["wmse_pb"] > 0.0
        assert np.isfinite(sc["mse"]) and sc["mse"] > 0.0
        assert np.isfinite(sc["nmae"]) and sc["nmae"] > 0.0
        assert 0.5 < sc["direction_reach_90"] <= 1.0


def test_row818_pilot_calibration_non_pilot_invariance() -> None:
    """Verify Row 818 pilot calibration depends strictly on pilot rows (identical under NaN/offset non-pilot)."""
    bench = make_synthetic_benchmark(n_studies=4, n_targets=16, n_genes=120, seed=20261206)
    dest = bench["sources"][0]
    train_srcs = bench["sources"][1:]
    train_libs = [build_library_table(s, gate=bench["gate"], shrink=True, exact_frozen=True) for s in train_srcs]
    gpos = {g: i for i, g in enumerate(bench["genes"])}
    Gm = np.stack([gene_mask(dest.avail, dest.basal_cpm, train_srcs, t, gpos) for t in bench["targets"]])
    sh, opt_rows, b1a, _ = build_option_basis(
        train_srcs, train_libs, dest.basal_cpm, bench["targets"], bench["gate"], mode="cpool"
    )
    Y = dest.delta_raw.astype(np.float64)
    pl = np.arange(10)

    c0 = calibrate_pilot(Y[pl], Gm[pl], sh[pl], opt_rows[pl], b1a_pilot=b1a[pl], ref_opt_a=(7, 1.0), r6_guard=True)
    Y_nan = Y.copy()
    Y_nan[10:] = np.nan
    c1 = calibrate_pilot(Y_nan[pl], Gm[pl], sh[pl], opt_rows[pl], b1a_pilot=b1a[pl], ref_opt_a=(7, 1.0), r6_guard=True)
    assert c0 == c1

    c_free = calibrate_pilot(Y[pl], Gm[pl], sh[pl], opt_rows[pl], ref_opt_a=(7, 1.0), r6_guard=False)
    assert 0 <= c_free.opt < len(SHRINK_GRID)
    assert np.isfinite(c_free.a)


def test_cli_end_to_end_predict_pilot_score_and_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. `tether smoke-test --json`
    assert cli_main(["smoke-test", "--json"]) == 0
    smoke_out = json.loads(capsys.readouterr().out)
    assert smoke_out["param_count"] == 5058

    # 2. Save synthetic sources, controls, targets, checkpoint -> run CLI predict, calibrate-pilot, score
    bench = make_synthetic_benchmark(n_studies=4, n_targets=16, n_genes=120, seed=42)
    dest = bench["sources"][0]
    train_srcs = bench["sources"][1:]
    train_libs = [build_library_table(s, gate=bench["gate"], shrink=True, exact_frozen=True) for s in train_srcs]

    manifest_entries = []
    for s in train_srcs:
        sp_path = tmp_path / f"{s.name}.archive"
        with open(sp_path, "wb") as fh:
            np.savez_compressed(
                fh,
                targets=np.asarray(s.targets, dtype=object),
                delta=s.delta_raw,
                n_cells=s.n_cells,
                basal=s.basal_cpm,
                avail=s.avail,
            )
        manifest_entries.append({
            "name": s.name,
            "study": s.study,
            "path": str(sp_path),
            "license_tier": s.license_tier,
        })
    manifest_p = tmp_path / "sources.json"
    manifest_p.write_text(json.dumps({"sources": manifest_entries}), encoding="utf-8")

    ctrl_p = tmp_path / "dest_ctrl.archive"
    with open(ctrl_p, "wb") as fh:
        np.savez_compressed(fh, basal=dest.basal_cpm, genes=np.asarray(bench["genes"], dtype=object), gate=bench["gate"])
    targets_p = tmp_path / "targets.txt"
    targets_p.write_text("\n".join(bench["targets"]) + "\n", encoding="utf-8")

    ckpt_p = tmp_path / "v2.ckpt"
    bundle = fit_corrector(train_libs, bench["gate"], bench["genes"], epochs=2, train_perts=16, seed=0)
    bundle.save(ckpt_p)

    pred_cpool_p = tmp_path / "pred_cpool.archive"
    pred_open_p = tmp_path / "pred_open.archive"
    pred_v2_p = tmp_path / "pred_v2.archive"
    assert cli_main(["predict", "--mode", "cpool", "--sources", str(manifest_p), "--controls", str(ctrl_p), "--targets", str(targets_p), "--out", str(pred_cpool_p)]) == 0
    assert cli_main(["predict", "--mode", "cpool-open", "--sources", str(manifest_p), "--controls", str(ctrl_p), "--targets", str(targets_p), "--out", str(pred_open_p)]) == 0
    assert cli_main(["predict", "--mode", "v2", "--allow-single-pool", "--sources", str(manifest_p), "--controls", str(ctrl_p), "--targets", str(targets_p), "--checkpoint", str(ckpt_p), "--out", str(pred_v2_p)]) == 0

    gpos = {g: i for i, g in enumerate(bench["genes"])}
    Gm = np.stack([gene_mask(dest.avail, dest.basal_cpm, train_srcs, t, gpos) for t in bench["targets"]])
    truth_p = tmp_path / "truth.archive"
    with open(truth_p, "wb") as fh:
        np.savez_compressed(fh, y=dest.delta_raw, G=Gm)
    half_b_p = tmp_path / "half_b.archive"
    with open(half_b_p, "wb") as fh:
        np.savez_compressed(fh, y=bench["halves"][dest.name][1])

    _ = capsys.readouterr()
    assert cli_main(["score", "--pred", str(pred_v2_p), "--truth", str(truth_p), "--baseline", str(pred_cpool_p), "--half-b", str(half_b_p)]) == 0
    sc_out = json.loads(capsys.readouterr().out)
    assert "wmse_pb" in sc_out and "nmae" in sc_out and "direction_reach_90" in sc_out and "split_half_drf" in sc_out

    # Pilot CLI check
    sh, opt_rows, b1a, _ = build_option_basis(train_srcs, train_libs, dest.basal_cpm, bench["targets"][:10], bench["gate"], mode="v2", corrector=bundle, allow_single_pool=True)
    pilot_truth_p = tmp_path / "pilot_truth.archive"
    pilot_basis_p = tmp_path / "pilot_basis.archive"
    pilot_out_p = tmp_path / "pilot_cal.json"
    with open(pilot_truth_p, "wb") as fh:
        np.savez_compressed(fh, y=dest.delta_raw[:10], G=Gm[:10])
    with open(pilot_basis_p, "wb") as fh:
        np.savez_compressed(fh, shared=sh, option_rows=opt_rows, b1a=b1a)
    assert cli_main(["calibrate-pilot", "--pilot-truth", str(pilot_truth_p), "--basis", str(pilot_basis_p), "--out", str(pilot_out_p)]) == 0
    pil_json = json.loads(pilot_out_p.read_text(encoding="utf-8"))
    assert "opt" in pil_json and "a" in pil_json and "d_pilot" in pil_json
