"""Standalone (no TETHER_REGISTERED_SRC required) unit tests covering Round 5/6/7 guards:
- GWPS AnnData HDF5 loader (`load_gwps_table`) + HDF5 superblock/user-block auto-dispatch (`_is_hdf5_file`)
- Unknown manifest `format` rejection (L5)
- Legacy `CorrectorBundle.load` `("cos", False)` metadata default (R6-1)
- SF1 / S2 checkpoint save/load validation guards
- S1 full-precision amplitude constants (`MODE_DEFAULT_CALIBRATION`) & CLI defaults without `--a`
- B1 `mode="v2"` unsplit refusal, strict-bool `added` guard, and CLI `genes` wiring for GWPS manifests
- Dense/sparse `cpm_gate` exact-5.0 CPM boundary & float32 counterexamples (G6-M1, SF2)
- Missing-target handling on `predict_context` and CLI `tether predict` (L5)
- M3 base-pool `b1a` in `build_option_basis(mode="v2")` & `exclude_holdout_sources` (VIP/Replogle same-line rule)
"""
from __future__ import annotations

import contextlib
import io
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from tether.calibrate import DEFAULT_SOURCE_LINES, exclude_holdout_sources
from tether.cli import _load_own_alias_file, _load_source_manifest, main as cli_main
from tether.corrector import NF, CorrectorBundle, Denoiser, fit_corrector
from tether.pool import (
    SourceTable,
    _is_hdf5_file,
    b1a_pool,
    build_library_table,
    cpm_gate,
    gene_mask,
    load_gwps_table,
    load_source_table,
    shrunk_cpm,
)
from tether.predict import (
    MODE_DEFAULT_CALIBRATION,
    build_option_basis,
    make_synthetic_benchmark,
    predict_context,
)


def _write_synthetic_gwps(path: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Create a small synthetic AnnData HDF5 GWPS fixture covering:
    - `num_cells_filtered` NaN falling back to `num_cells_unfiltered`
    - duplicate gene symbol keeping first occurrence
    - cell-weighted guide collapse across multiple rows + multiple non-targeting controls
    """
    genes = [f"G{i:03d}" for i in range(12)]
    var_names = ["ENSG0", "ENSG1", "ENSG2", "ENSG3_FIRST", "ENSG3_DUP", "ENSG_UNMAPPED", "ENSG7"]
    var_gene_names = ["G000", "G001", "G002", "G003", "G003", "NOT_ON_AXIS", "G007"]
    obs_names = [
        "0_non-targeting_P1P2_ENSG0",
        "1_Non-Targeting_P1P2_ENSG0",
        "2_G000_P1P2_ENSG0",
        "3_G000_P1P2_ENSG0",
        "4_G001_P1P2_ENSG1",
    ]
    n_filt = np.array([100.0, np.nan, 40.0, 60.0, np.nan], dtype=np.float64)
    n_unfilt = np.array([110.0, 50.0, 45.0, 65.0, 80.0], dtype=np.float64)
    X = np.array(
        [
            [10.0, 20.0, 30.0, 40.0, 999.0, 50.0, 15.0],
            [16.0, 26.0, 36.0, 46.0, 888.0, 56.0, 21.0],
            [2.0, 22.0, 28.0, 44.0, 777.0, 48.0, 18.0],
            [4.0, 24.0, 32.0, 38.0, 666.0, 52.0, 12.0],
            [12.0, 5.0, 33.0, 41.0, 555.0, 49.0, 25.0],
        ],
        dtype=np.float32,
    )
    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame({"num_cells_filtered": n_filt, "num_cells_unfiltered": n_unfilt}, index=obs_names),
        var=pd.DataFrame({"gene_name": var_gene_names}, index=var_names),
    )
    adata.write_h5ad(path)

    # Exact closed-form reference (first-occurrence G003 at col 3, NOT col 4; NaN falls back to unfiltered)
    eff_n = np.array([100.0, 50.0, 40.0, 60.0, 80.0], dtype=np.float64)
    dst_idx = np.array([0, 1, 2, 3, 7], dtype=np.intp)
    src_idx = np.array([0, 1, 2, 3, 6], dtype=np.intp)
    acc = np.zeros((3, len(genes)), dtype=np.float64)
    acc[0, dst_idx] = X[0, src_idx].astype(np.float64) * eff_n[0] + X[1, src_idx].astype(np.float64) * eff_n[1]
    acc[1, dst_idx] = X[2, src_idx].astype(np.float64) * eff_n[2] + X[3, src_idx].astype(np.float64) * eff_n[3]
    acc[2, dst_idx] = X[4, src_idx].astype(np.float64) * eff_n[4]
    cpm = shrunk_cpm(acc, ctrl=0, prior_counts=0.0)
    avail = np.zeros(len(genes), dtype=bool)
    avail[dst_idx] = True
    expected_delta = np.log2((cpm + 2.0) / (cpm[0] + 2.0)).astype(np.float32)
    expected_delta[:, ~avail] = 0.0
    expected_basal = cpm[0].astype(np.float32).astype(np.float64)
    return genes, expected_delta, expected_basal, avail


def test_standalone_gwps_loader_hdf5_userblock_and_format_validation(tmp_path: Path) -> None:
    # Synthetic AnnData HDF5 fixture (tests use .adata/.archive/.ckpt; see PARITY_AND_LIMITATIONS.md)
    gwps_path = tmp_path / "syn_gwps.adata"
    genes, expected_delta, expected_basal, expected_avail = _write_synthetic_gwps(gwps_path)

    assert _is_hdf5_file(gwps_path) is True
    assert _is_hdf5_file(tmp_path / "missing_file") is False

    # Direct load_gwps_table & HDF5 auto-dispatch in load_source_table (None and explicit "auto")
    src_direct = load_gwps_table(gwps_path, genes=genes, name="GWPS", study="Replogle")
    src_auto = load_source_table(gwps_path, name="GWPS", study="Replogle", genes=genes)
    src_auto_explicit = load_source_table(gwps_path, name="GWPS", study="Replogle", genes=genes, fmt="auto")
    src_fmt = load_source_table(gwps_path, name="GWPS", study="Replogle", genes=genes, fmt="gwps")
    for src in (src_direct, src_auto, src_auto_explicit, src_fmt):
        assert src.targets == ["non-targeting", "G000", "G001"]
        assert np.array_equal(src.avail, expected_avail)
        assert np.array_equal(src.delta_raw, expected_delta)
        assert np.array_equal(src.basal_cpm, expected_basal)
        assert np.allclose(src.n_cells, np.array([150.0, 100.0, 80.0]))

    # Missing `genes` on GWPS raises cleanly
    with pytest.raises(ValueError, match="canonical `genes`"):
        load_source_table(gwps_path, name="GWPS")

    # L5: HDF5 files with 512-byte and 2048-byte user blocks are recognized by _is_hdf5_file and dispatched
    for ub_size in (512, 2048):
        ub_path = tmp_path / f"userblock_{ub_size}_gwps.adata"
        with h5py.File(gwps_path, "r") as src_h5, h5py.File(ub_path, "w", userblock_size=ub_size) as dst_h5:
            for k, v in src_h5.attrs.items():
                dst_h5.attrs[k] = v
            for k in src_h5.keys():
                src_h5.copy(k, dst_h5)
        with open(ub_path, "rb") as fh:
            assert fh.read(8) != b"\x89HDF\r\n\x1a\n"
            fh.seek(ub_size)
            assert fh.read(8) == b"\x89HDF\r\n\x1a\n"
        assert _is_hdf5_file(ub_path) is True
        src_ub = load_source_table(ub_path, name=f"GWPS_UB_{ub_size}", study="Replogle", genes=genes)
        assert np.array_equal(src_ub.delta_raw, expected_delta)

    # L5: Unknown manifest/loader format raises ValueError instead of falling through
    with pytest.raises(ValueError, match="unknown source format"):
        load_source_table(gwps_path, name="GWPS", genes=genes, fmt="parquet")
    bad_man = tmp_path / "bad_fmt_manifest.json"
    bad_man.write_text(
        json.dumps({"sources": [{"name": "GWPS", "path": str(gwps_path), "format": "csv"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown source format"):
        _load_source_manifest(bad_man, gate=np.ones(len(genes), dtype=bool), exact_frozen=True, sd_floor=1e-6, genes=genes)

    # CLI genes wiring: both `tether predict` and `tether fit` load a GWPS HDF5 source via manifest
    gwps_path2 = tmp_path / "syn_gwps2.adata"
    _write_synthetic_gwps(gwps_path2)
    man_gwps = tmp_path / "gwps_manifest.json"
    man_gwps.write_text(
        json.dumps(
            {
                "sources": [
                    {"name": "GWPS_A", "study": "S1", "path": str(gwps_path)},
                    {"name": "GWPS_B", "study": "S2", "path": str(gwps_path2)},
                ]
            }
        ),
        encoding="utf-8",
    )
    gate = np.ones(len(genes), dtype=bool)
    ctrl_p = tmp_path / "ctrl.archive"
    with open(ctrl_p, "wb") as fh:
        np.savez(fh, basal=expected_basal, genes=np.asarray(genes, dtype=object), gate=gate, avail=expected_avail)
    tgt_p = tmp_path / "targets.txt"
    tgt_p.write_text("G000\nG001\n", encoding="utf-8")
    out_pred = tmp_path / "pred_gwps.archive"
    assert cli_main([
        "predict", "--mode", "cpool",
        "--sources", str(man_gwps),
        "--controls", str(ctrl_p),
        "--targets", str(tgt_p),
        "--out", str(out_pred),
    ]) == 0
    assert out_pred.exists()

    out_ck = tmp_path / "fit_gwps.ckpt"
    assert cli_main([
        "fit",
        "--sources", str(man_gwps),
        "--controls", str(ctrl_p),
        "--epochs", "1",
        "--batch-size", "2",
        "--train-perts", "3",
        "--out", str(out_ck),
    ]) == 0
    assert out_ck.exists()


def test_standalone_checkpoint_legacy_default_and_sf1_s2_guards(tmp_path: Path) -> None:
    torch.manual_seed(123)
    model = Denoiser(nf=NF, h=64, gain_band=0.25, resid_cap=0.10)
    feat_mu = np.zeros(NF, dtype=np.float32)
    feat_sd = np.ones(NF, dtype=np.float32)
    blind_lb = np.linspace(0.5, 3.5, 20, dtype=np.float32)

    base_ck = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "feat_mu": feat_mu,
        "feat_sd": feat_sd,
        "nf": NF,
        "h": 64,
        "gain_band": 0.25,
        "resid_cap": 0.10,
        "gain_zero": False,
        "src_enc": False,
        "args": {"blind_dest": False},
    }

    # R6-1: Legacy checkpoint without train_loss/exclude_own defaults to ("cos", False)
    legacy_p = tmp_path / "legacy_v1.ckpt"
    torch.save(base_ck, legacy_p)
    loaded_legacy = CorrectorBundle.load(legacy_p)
    assert loaded_legacy.train_loss == "cos"
    assert loaded_legacy.exclude_own is False

    # SF1: save() blind_dest / dest_blind_lb consistency
    with pytest.raises(ValueError, match="dest_blind_lb"):
        CorrectorBundle(
            model=model, feat_mu=feat_mu, feat_sd=feat_sd, gain_band=0.25, resid_cap=0.10,
            train_loss="wmse", exclude_own=True, blind_dest=True, dest_blind_lb=None,
        ).save(tmp_path / "bad_save_blind.ckpt")
    with pytest.raises(ValueError, match="dest_blind_lb"):
        CorrectorBundle(
            model=model, feat_mu=feat_mu, feat_sd=feat_sd, gain_band=0.25, resid_cap=0.10,
            train_loss="wmse", exclude_own=True, blind_dest=False, dest_blind_lb=blind_lb,
        ).save(tmp_path / "bad_save_nonblind.ckpt")

    # SF1: load() rejects non-blind with supplied or stray dest_blind_lb; blind without or conflicting vector
    with pytest.raises(ValueError, match="non-blind checkpoint"):
        CorrectorBundle.load(legacy_p, dest_blind_lb=blind_lb)
    stray_p = tmp_path / "stray_nonblind.ckpt"
    torch.save(dict(base_ck, dest_blind_lb=blind_lb), stray_p)
    with pytest.raises(ValueError, match="non-blind checkpoint"):
        CorrectorBundle.load(stray_p)

    blind_p = tmp_path / "blind_no_vec.ckpt"
    torch.save(dict(base_ck, args={"blind_dest": True, "train_loss": "wmse", "exclude_own": True}), blind_p)
    with pytest.raises(ValueError, match="dest_blind_lb"):
        CorrectorBundle.load(blind_p)
    ok_blind = CorrectorBundle.load(blind_p, dest_blind_lb=blind_lb)
    assert ok_blind.blind_dest is True and np.array_equal(ok_blind.dest_blind_lb, blind_lb)

    blind_saved = tmp_path / "blind_saved.ckpt"
    ok_blind.save(blind_saved)
    with pytest.raises(ValueError, match="differs from checkpoint"):
        CorrectorBundle.load(blind_saved, dest_blind_lb=blind_lb + 1.0)

    # S2: reject every unsupported checkpoint option
    for tag, patch in (
        ("nf", {"nf": 15}),
        ("gain_zero", {"gain_zero": True}),
        ("src_enc", {"src_enc": True}),
        ("lowexpr", {"args": {"blind_dest": False, "lowexpr_features": True}}),
        ("gz_out", {"args": {"blind_dest": False, "gain_zero_outside": True}}),
        ("train_gate", {"args": {"blind_dest": False, "train_gate": "full"}}),
        ("tau", {"args": {"blind_dest": False, "pool_basal_tau": 0.2}}),
        ("rule", {"args": {"blind_dest": False, "pool_rule": "post8"}}),
        ("weights", {"args": {"blind_dest": False, "pool_weights": "S1=0.5"}}),
        ("groups", {"args": {"blind_dest": False, "pool_groups": "S1+S2"}}),
        ("sim_json", {"args": {"blind_dest": False, "pool_sim_json": "sim.json"}}),
        ("cd4_counts", {"args": {"blind_dest": False, "pool_cd4_counts": "cd4.json"}}),
    ):
        p_bad = tmp_path / f"bad_{tag}.ckpt"
        torch.save(dict(base_ck, **patch), p_bad)
        with pytest.raises(ValueError, match="unsupported checkpoint"):
            CorrectorBundle.load(p_bad)


def test_standalone_s1_full_precision_v2_guards_missing_targets_and_m3(tmp_path: Path) -> None:
    # S1: full-precision amplitude defaults
    assert MODE_DEFAULT_CALIBRATION == {
        "cpool": (7, 1.2377311505521127),
        "cpool-open": (7, 1.2377311505521127),
        "v1": (7, 0.9902998026707895),
        "v2": (7, 1.327768903792506),
    }

    bench = make_synthetic_benchmark(n_studies=5, n_targets=10, n_genes=48, seed=707)
    dest = bench["sources"][0]
    base_srcs = bench["sources"][1:4]
    ext_srcs = bench["sources"][1:5]
    gate = bench["gate"]
    genes = bench["genes"]
    targets = bench["targets"][:5]

    base_libs = [build_library_table(s, gate=gate, shrink=True, exact_frozen=True) for s in base_srcs]
    ext_libs = [build_library_table(s, gate=gate, shrink=True, exact_frozen=True) for s in ext_srcs]
    bundle = fit_corrector(base_libs, gate=gate, genes=genes, epochs=1, train_perts=10, seed=0)

    # B1: unsplit mode="v2" raises by default on both predict_context and build_option_basis
    with pytest.raises(ValueError, match="corrector_libs"):
        predict_context(ext_srcs, ext_libs, dest.basal_cpm, targets, genes, gate, mode="v2", corrector=bundle)
    with pytest.raises(ValueError, match="corrector_libs"):
        build_option_basis(ext_srcs, ext_libs, dest.basal_cpm, targets, gate, mode="v2", corrector=bundle)

    # M3 (a): build_option_basis(mode="v2", corrector_libs=base_libs) computes b1a on BASE pool (not extended)
    _sh, _opts, b1a_v2, _rho = build_option_basis(
        ext_srcs, ext_libs, dest.basal_cpm, targets, gate, mode="v2", corrector=bundle, corrector_libs=base_libs
    )
    b1a_base_ref = np.stack([b1a_pool(base_srcs, t) for t in targets], axis=0)
    b1a_ext_ref = np.stack([b1a_pool(ext_srcs, t) for t in targets], axis=0)
    assert np.allclose(b1a_v2, b1a_base_ref, rtol=0.0, atol=1e-12)
    assert float(np.max(np.abs(b1a_v2 - b1a_ext_ref))) > 1e-4

    # F3 / R3: build_option_basis(mode="v2", corrector_libs=...) MUST raise (never silently fall back
    # to the extended pool or shrink Pb) on total, partial, or empty corrector_libs mismatch.
    renamed_base_libs = [
        build_library_table(
            SimpleNamespace(**{**s.__dict__, "name": f"RENAMED_{s.name}"}),
            gate=gate,
            shrink=True,
            exact_frozen=True,
        )
        for s in base_srcs
    ]
    with pytest.raises(ValueError, match="matched no base SourceTable"):
        build_option_basis(
            ext_srcs, ext_libs, dest.basal_cpm, targets, gate, mode="v2", corrector=bundle, corrector_libs=renamed_base_libs
        )
    partial_mismatch_libs = [base_libs[0], base_libs[1], renamed_base_libs[2]]
    with pytest.raises(ValueError, match="unmatched base library"):
        build_option_basis(
            ext_srcs, ext_libs, dest.basal_cpm, targets, gate, mode="v2", corrector=bundle, corrector_libs=partial_mismatch_libs
        )
    with pytest.raises(ValueError, match="matched no base SourceTable"):
        build_option_basis(
            ext_srcs, ext_libs, dest.basal_cpm, targets, gate, mode="v2", corrector=bundle, corrector_libs=[]
        )

    # Explicit b1a_sources overrides base-source matching (for total or partial mismatch; empty raises)
    subset_b1a_srcs = base_srcs[:2]
    _sh2, _opts2, b1a_custom, _rho2 = build_option_basis(
        ext_srcs, ext_libs, dest.basal_cpm, targets, gate,
        mode="v2", corrector=bundle, corrector_libs=partial_mismatch_libs, b1a_sources=subset_b1a_srcs,
    )
    b1a_sub_ref = np.stack([b1a_pool(subset_b1a_srcs, t) for t in targets], axis=0)
    assert np.allclose(b1a_custom, b1a_sub_ref, rtol=0.0, atol=1e-12)
    assert float(np.max(np.abs(b1a_custom - b1a_base_ref))) > 1e-4
    with pytest.raises(ValueError, match="b1a_sources must be non-empty"):
        build_option_basis(
            ext_srcs, ext_libs, dest.basal_cpm, targets, gate,
            mode="v2", corrector=bundle, corrector_libs=base_libs, b1a_sources=[],
        )

    # M3 (b): exclude_holdout_sources drops same-study sources and VIP (K562) whenever Replogle is held out,
    # and handles custom unmapped K562 names via explicit source_lines.
    assert DEFAULT_SOURCE_LINES["VIP"] == "K562"
    pool_15 = [
        SimpleNamespace(name=n, study=st)
        for n, st in (
            ("HCT116", "Orion"), ("HEK293T", "Orion"), ("K562", "Replogle"), ("RPE1", "Replogle"),
            ("HepG2", "Nadig"), ("Jurkat", "Nadig"), ("KOLF", "KOLF"), ("H1", "H1"), ("H1R", "H1"),
            ("CD4_Rest", "CD4"), ("CD4_8h", "CD4"), ("CD4_48h", "CD4"),
            ("VIP", "VIPerturb"), ("DLD1", "Genentech-DLD1"), ("TELO", "IGVF-teloHAEC"),
        )
    ]
    all_names = {it.name for it in pool_15}
    expected_dropped = {
        "Orion": {"HCT116", "HEK293T"},
        "Replogle": {"K562", "RPE1", "VIP"},
        "Nadig": {"HepG2", "Jurkat"},
        "KOLF": {"KOLF"},
        "H1": {"H1", "H1R"},
        "CD4": {"CD4_Rest", "CD4_8h", "CD4_48h"},
    }
    for st, drop in expected_dropped.items():
        kept = {it.name for it in exclude_holdout_sources(pool_15, st)}
        assert kept == all_names - drop
    pool_16 = pool_15 + [SimpleNamespace(name="CUSTOM_K562", study="ExtStudy")]
    assert "CUSTOM_K562" not in {
        it.name for it in exclude_holdout_sources(pool_16, "Replogle", source_lines={"CUSTOM_K562": "K562"})
    }

    # Standalone OR-defined check: predict_context.defined is union (OR), not intersection (AND), of measuring sources' avail
    avail_a = np.zeros(len(genes), dtype=bool)
    avail_a[: len(genes) // 2] = True
    avail_b = np.zeros(len(genes), dtype=bool)
    avail_b[len(genes) // 4 :] = True
    s_or_a = SimpleNamespace(**{**base_srcs[0].__dict__, "avail": avail_a})
    s_or_b = SimpleNamespace(**{**base_srcs[1].__dict__, "avail": avail_b})
    l_or_a = build_library_table(s_or_a, gate=gate, shrink=True, exact_frozen=True)
    l_or_b = build_library_table(s_or_b, gate=gate, shrink=True, exact_frozen=True)
    res_or = predict_context([s_or_a, s_or_b], [l_or_a, l_or_b], dest.basal_cpm, targets[:2], genes, gate, mode="cpool")
    assert np.array_equal(res_or.defined[0], avail_a | avail_b)
    assert not np.array_equal(res_or.defined[0], avail_a & avail_b)

    # CLI v2 unsplit refusal, all-added refusal, strict-bool added guard, and L5 missing-target handling
    entries_added, entries_plain = [], []
    base_names = {s.name for s in base_srcs}
    for s in ext_srcs:
        sp_p = tmp_path / f"{s.name}.archive"
        with open(sp_p, "wb") as fh:
            np.savez(
                fh,
                targets=np.asarray(s.targets, dtype=object),
                delta=s.delta_raw,
                n_cells=s.n_cells,
                basal=s.basal_cpm,
                avail=s.avail,
            )
        entries_added.append({"name": s.name, "study": s.study, "path": str(sp_p), "added": s.name not in base_names})
        entries_plain.append({"name": s.name, "study": s.study, "path": str(sp_p)})

    man_added = tmp_path / "man_added.json"
    man_added.write_text(json.dumps({"sources": entries_added}), encoding="utf-8")
    man_plain = tmp_path / "man_plain.json"
    man_plain.write_text(json.dumps({"sources": entries_plain}), encoding="utf-8")
    man_str = tmp_path / "man_str.json"
    man_str.write_text(json.dumps({"sources": [dict(e, added="false") for e in entries_plain]}), encoding="utf-8")
    man_all = tmp_path / "man_all.json"
    man_all.write_text(json.dumps({"sources": [dict(e, added=True) for e in entries_plain]}), encoding="utf-8")

    ctrl_p = tmp_path / "ctrl.archive"
    with open(ctrl_p, "wb") as fh:
        np.savez(fh, basal=dest.basal_cpm, genes=np.asarray(genes, dtype=object), gate=gate, avail=dest.avail)
    ck_p = tmp_path / "v2.ckpt"
    bundle.save(ck_p)
    tgt_miss_p = tmp_path / "targets_with_missing.txt"
    tgt_miss_p.write_text("\n".join(list(targets[:2]) + ["NO_SUCH_TARGET"]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="corrector_libs"):
        cli_main(["predict", "--mode", "v2", "--sources", str(man_plain), "--controls", str(ctrl_p),
                  "--targets", str(tgt_miss_p), "--checkpoint", str(ck_p), "--out", str(tmp_path / "p1.archive")])
    with pytest.raises(ValueError, match="must be a boolean"):
        cli_main(["predict", "--mode", "v2", "--sources", str(man_str), "--controls", str(ctrl_p),
                  "--targets", str(tgt_miss_p), "--checkpoint", str(ck_p), "--out", str(tmp_path / "p2.archive")])
    with pytest.raises(ValueError, match="base corrector pool is empty"):
        cli_main(["predict", "--mode", "v2", "--sources", str(man_all), "--controls", str(ctrl_p),
                  "--targets", str(tgt_miss_p), "--checkpoint", str(ck_p), "--out", str(tmp_path / "p3.archive")])

    out_ok = tmp_path / "pred_ok.archive"
    assert cli_main([
        "predict", "--mode", "v2",
        "--sources", str(man_added),
        "--controls", str(ctrl_p),
        "--targets", str(tgt_miss_p),
        "--checkpoint", str(ck_p),
        "--out", str(out_ok),
    ]) == 0
    arc = np.load(out_ok, allow_pickle=True)
    assert float(arc["a"]) == 1.327768903792506
    assert [str(x) for x in arc["missing_targets"]] == ["NO_SUCH_TARGET"]
    assert not bool(arc["defined"][2].any())
    assert np.all(arc["pred"][2] == 0.0)
    assert bool(arc["defined"][0].any())


def test_standalone_cpm_gate_dense_sparse_exact_5_boundary() -> None:
    # Exact 5.0 CPM excluded (strict '>', kills G6-M1 standalone)
    X_exact5 = np.array([[1_000_000.0 - 5.0, 5.0, 0.0]], dtype=np.float32)
    Xs_exact5 = sp.csr_matrix(X_exact5)
    g_dense = cpm_gate(X_exact5, min_cpm=5.0)
    g_sparse = cpm_gate(Xs_exact5, min_cpm=5.0)
    assert np.array_equal(g_dense, np.array([True, False, False]))
    assert np.array_equal(g_sparse, g_dense)

    # Dense vs CSR float32 rounding boundaries (kills SF2 standalone)
    X_1 = np.array([[7_800_000.0 - 39.0, 39.0]], dtype=np.float32)
    assert np.array_equal(cpm_gate(X_1, 5.0), cpm_gate(sp.csr_matrix(X_1), 5.0))
    assert bool(cpm_gate(X_1, 5.0)[1]) is True

    k6 = np.array([106, 389, 71, 359, 319, 337], dtype=np.float32)
    X_6 = np.column_stack([k6 * 200_000.0 - k6, k6]).astype(np.float32)
    assert np.array_equal(cpm_gate(X_6, 5.0), cpm_gate(sp.csr_matrix(X_6), 5.0))
    assert bool(cpm_gate(X_6, 5.0)[1]) is True


def test_standalone_fit_cli_own_alias_semantics_and_warning(tmp_path: Path) -> None:
    """Verify F2 own-alias semantics (kills O14 wrong-column alias & O17 axis-symbol precedence):
    1. `tether fit --exclude-own` without `--own-alias` emits a UserWarning.
    2. Mapping an off-axis target (`OLD_G002` -> `G002`) via `--own-alias` (both `{"map": ...}`
       and flat JSON) zeroes ONLY column `gpos["G002"]` and matches a direct on-axis `G002` fit
       bit-for-bit (catches O14: alias zeroing a wrong column).
    3. When a target symbol IS already on the gene axis (`G001`), its direct column takes precedence
       and an `own_alias` entry pointing `G001` elsewhere is ignored (catches O17).
    4. `gene_mask` obeys the same direct-before-alias precedence.
    """
    rng = np.random.default_rng(20261207)
    n_genes = 24
    genes = [f"G{i:03d}" for i in range(n_genes)]
    gpos = {g: i for i, g in enumerate(genes)}
    targets_aliased = ["OLD_G002", "G001", "G003", "G004"]
    targets_direct = ["G002", "G001", "G003", "G004"]
    gate = np.ones(n_genes, dtype=bool)
    basal = np.full(n_genes, 50.0, dtype=np.float64)
    avail = np.ones(n_genes, dtype=bool)
    n_cells = np.full(len(targets_aliased), 100.0, dtype=np.float64)

    deltas: dict[str, np.ndarray] = {}
    entries_aliased, entries_direct = [], []
    for name in ("S1", "S2"):
        delta = rng.normal(0.0, 0.25, size=(len(targets_aliased), n_genes)).astype(np.float32)
        # Distinct strong knockdowns across multiple columns so zeroing ANY wrong column alters weights
        delta[0, 0] = -2.2
        delta[0, 1] = +2.5
        delta[0, 2] = -4.5  # true aliased own gene G002
        delta[0, 3] = +3.0
        delta[1, 1] = -4.2  # direct on-axis own gene G001
        delta[1, 5] = +3.8  # decoy target for O17 alias override
        deltas[name] = delta

        p_a = tmp_path / f"{name}_aliased.archive"
        with open(p_a, "wb") as fh:
            np.savez(fh, targets=np.asarray(targets_aliased, dtype=object), delta=delta, n_cells=n_cells, basal=basal, avail=avail)
        entries_aliased.append({"name": name, "study": name, "path": str(p_a)})

        p_d = tmp_path / f"{name}_direct.archive"
        with open(p_d, "wb") as fh:
            np.savez(fh, targets=np.asarray(targets_direct, dtype=object), delta=delta, n_cells=n_cells, basal=basal, avail=avail)
        entries_direct.append({"name": name, "study": name, "path": str(p_d)})

    man_aliased = tmp_path / "man_aliased.json"
    man_aliased.write_text(json.dumps({"sources": entries_aliased}), encoding="utf-8")
    man_direct = tmp_path / "man_direct.json"
    man_direct.write_text(json.dumps({"sources": entries_direct}), encoding="utf-8")
    ctrl_p = tmp_path / "ctrl.archive"
    with open(ctrl_p, "wb") as fh:
        np.savez(fh, basal=basal, genes=np.asarray(genes, dtype=object), gate=gate)

    alias_wrapped = tmp_path / "own_alias_wrapped.json"
    alias_wrapped.write_text(json.dumps({"map": {"OLD_G002": "G002"}}), encoding="utf-8")
    alias_flat = tmp_path / "own_alias_flat.json"
    alias_flat.write_text(json.dumps({"OLD_G002": "G002"}), encoding="utf-8")
    alias_wrong = tmp_path / "own_alias_wrong.json"
    alias_wrong.write_text(json.dumps({"map": {"OLD_G002": "G003"}}), encoding="utf-8")
    alias_on_axis_decoy = tmp_path / "own_alias_on_axis_decoy.json"
    alias_on_axis_decoy.write_text(json.dumps({"map": {"G001": "G005"}}), encoding="utf-8")

    common_flags = [
        "--controls", str(ctrl_p),
        "--train-loss", "wmse", "--exclude-own",
        "--epochs", "2", "--batch-size", "4", "--train-perts", "4", "--seed", "0",
    ]

    # 1. Warning contract (F2 / R7 / N5; kills N5-N9 & stacklevel<3):
    # (a) Missing --own-alias with --exclude-own emits UserWarning pointing at caller (stacklevel=3).
    this_test_file = Path(__file__).resolve()
    ck_no_alias = tmp_path / "fit_no_alias.ckpt"
    with warnings.catch_warnings(record=True) as w_no_alias:
        warnings.simplefilter("always")
        assert cli_main(["fit", "--sources", str(man_aliased)] + common_flags + ["--out", str(ck_no_alias)]) == 0
    own_w_missing = [w for w in w_no_alias if "--own-alias" in str(w.message)]
    assert len(own_w_missing) == 1
    assert own_w_missing[0].category is UserWarning
    msg_missing = str(own_w_missing[0].message)
    assert "Tether-v2" in msg_missing and "wmse_on_all" in msg_missing
    assert "is enabled" in msg_missing and "was set" not in msg_missing
    assert "q81.py" not in msg_missing and "no refit" not in msg_missing
    assert Path(own_w_missing[0].filename).resolve() == this_test_file

    help_buf = io.StringIO()
    with contextlib.redirect_stdout(help_buf), pytest.raises(SystemExit) as help_exc:
        cli_main(["fit", "--help"])
    assert help_exc.value.code == 0
    help_text = help_buf.getvalue()
    assert "--own-alias" in help_text and "Tether-v2" in help_text and "q81.py" not in help_text

    # (b) Empty alias files ({} and {"map": {}}) do NOT silence the UserWarning under --exclude-own.
    alias_empty_flat = tmp_path / "own_alias_empty_flat.json"
    alias_empty_flat.write_text("{}", encoding="utf-8")
    alias_empty_wrapped = tmp_path / "own_alias_empty_wrapped.json"
    alias_empty_wrapped.write_text(json.dumps({"map": {}}), encoding="utf-8")
    for tag, empty_p in (("flat", alias_empty_flat), ("wrapped", alias_empty_wrapped)):
        with warnings.catch_warnings(record=True) as w_empty:
            warnings.simplefilter("always")
            assert cli_main([
                "fit", "--sources", str(man_aliased), "--own-alias", str(empty_p),
                *common_flags, "--out", str(tmp_path / f"fit_empty_{tag}.ckpt"),
            ]) == 0
        own_w_empty = [w for w in w_empty if "--own-alias" in str(w.message)]
        assert len(own_w_empty) == 1
        assert own_w_empty[0].category is UserWarning
        msg_empty = str(own_w_empty[0].message)
        assert "empty" in msg_empty and "Tether-v2" in msg_empty and "wmse_on_all" in msg_empty
        assert "q81.py" not in msg_empty and "no refit" not in msg_empty
        assert Path(own_w_empty[0].filename).resolve() == this_test_file

    # (c) --no-exclude-own WITHOUT --own-alias emits NO own-alias warning (kills N6, N7).
    no_excl_flags = [
        "--controls", str(ctrl_p),
        "--train-loss", "cos", "--no-exclude-own",
        "--epochs", "1", "--batch-size", "4", "--train-perts", "4", "--seed", "0",
    ]
    with warnings.catch_warnings(record=True) as w_no_excl:
        warnings.simplefilter("always")
        assert cli_main([
            "fit", "--sources", str(man_aliased), *no_excl_flags,
            "--out", str(tmp_path / "fit_no_excl.ckpt"),
        ]) == 0
    assert not [w for w in w_no_excl if "--own-alias" in str(w.message)]

    # (d) --no-exclude-own WITH --own-alias emits a UserWarning reporting the map is ignored (stacklevel=3).
    for tag, p_unused in (("nonempty", alias_wrapped), ("empty", alias_empty_flat)):
        with warnings.catch_warnings(record=True) as w_unused:
            warnings.simplefilter("always")
            assert cli_main([
                "fit", "--sources", str(man_aliased), "--own-alias", str(p_unused),
                *no_excl_flags, "--out", str(tmp_path / f"fit_no_excl_unused_{tag}.ckpt"),
            ]) == 0
        own_w_unused = [w for w in w_unused if "--own-alias" in str(w.message)]
        assert len(own_w_unused) == 1
        assert own_w_unused[0].category is UserWarning
        assert "--no-exclude-own" in str(own_w_unused[0].message)
        assert "ignored" in str(own_w_unused[0].message)
        assert Path(own_w_unused[0].filename).resolve() == this_test_file

    # 2. Exact column pinning (kills O14) & no warning when non-empty --own-alias is passed (kills N6):
    # aliased OLD_G002->G002 matches direct G002 fit bit-for-bit.
    ck_direct = tmp_path / "fit_direct.ckpt"
    ck_wrapped = tmp_path / "fit_wrapped.ckpt"
    ck_flat = tmp_path / "fit_flat.ckpt"
    ck_wrong = tmp_path / "fit_wrong.ckpt"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert cli_main(["fit", "--sources", str(man_direct)] + common_flags + ["--out", str(ck_direct)]) == 0
    with warnings.catch_warnings(record=True) as w_wrapped:
        warnings.simplefilter("always")
        assert cli_main(["fit", "--sources", str(man_aliased), "--own-alias", str(alias_wrapped)] + common_flags + ["--out", str(ck_wrapped)]) == 0
    assert not [w for w in w_wrapped if "--own-alias" in str(w.message)]
    with warnings.catch_warnings(record=True) as w_flat:
        warnings.simplefilter("always")
        assert cli_main(["fit", "--sources", str(man_aliased), "--own-alias", str(alias_flat)] + common_flags + ["--out", str(ck_flat)]) == 0
    assert not [w for w in w_flat if "--own-alias" in str(w.message)]
    with warnings.catch_warnings(record=True) as w_wrong:
        warnings.simplefilter("always")
        assert cli_main(["fit", "--sources", str(man_aliased), "--own-alias", str(alias_wrong)] + common_flags + ["--out", str(ck_wrong)]) == 0
    assert not [w for w in w_wrong if "--own-alias" in str(w.message)]

    def _flat_weights(ck_path: Path) -> torch.Tensor:
        b = CorrectorBundle.load(ck_path)
        return torch.cat([p.detach().reshape(-1) for p in b.model.parameters()])

    w_no_alias = _flat_weights(ck_no_alias)
    w_direct = _flat_weights(ck_direct)
    w_wrapped = _flat_weights(ck_wrapped)
    w_flat = _flat_weights(ck_flat)
    w_wrong = _flat_weights(ck_wrong)

    assert torch.allclose(w_wrapped, w_direct, rtol=0.0, atol=1e-7)
    assert torch.allclose(w_flat, w_direct, rtol=0.0, atol=1e-7)
    assert float(torch.max(torch.abs(w_wrapped - w_no_alias))) > 1e-4
    assert float(torch.max(torch.abs(w_wrapped - w_wrong))) > 1e-4

    # 3. Direct-symbol precedence (kills O17): G001 is already on axis, so {"G001": "G005"} MUST be ignored
    ck_decoy = tmp_path / "fit_on_axis_decoy.ckpt"
    assert cli_main(["fit", "--sources", str(man_direct), "--own-alias", str(alias_on_axis_decoy)] + common_flags + ["--out", str(ck_decoy)]) == 0
    w_decoy = _flat_weights(ck_decoy)
    assert torch.allclose(w_decoy, w_direct, rtol=0.0, atol=1e-7)

    # Confirm via direct Python fit_corrector that zeroing col 5 instead of col 1 genuinely changes weights
    # (verifying the fixture has power to detect O17).
    srcs_direct = [
        SourceTable(name, name, targets_direct, deltas[name], n_cells, basal, avail)
        for name in ("S1", "S2")
    ]
    libs_direct = [build_library_table(s, gate=gate, shrink=True, exact_frozen=True) for s in srcs_direct]
    b_api_direct = fit_corrector(libs_direct, gate=gate, genes=genes, train_loss="wmse", exclude_own=True, epochs=2, batch_size=4, train_perts=4, seed=0)
    b_api_decoy = fit_corrector(
        libs_direct, gate=gate, genes=genes, train_loss="wmse", exclude_own=True,
        own_alias={"G001": "G005"}, epochs=2, batch_size=4, train_perts=4, seed=0,
    )
    # Rename G001 to off-axis ALIAS_G005 mapped to G005 to prove col-5 zeroing shifts weights noticeably
    srcs_col5 = [
        SourceTable(name, name, ["G002", "ALIAS_G005", "G003", "G004"], deltas[name], n_cells, basal, avail)
        for name in ("S1", "S2")
    ]
    libs_col5 = [build_library_table(s, gate=gate, shrink=True, exact_frozen=True) for s in srcs_col5]
    b_api_col5 = fit_corrector(
        libs_col5, gate=gate, genes=genes, train_loss="wmse", exclude_own=True,
        own_alias={"ALIAS_G005": "G005"}, epochs=2, batch_size=4, train_perts=4, seed=0,
    )
    w_api_direct = torch.cat([p.detach().reshape(-1) for p in b_api_direct.model.parameters()])
    w_api_decoy = torch.cat([p.detach().reshape(-1) for p in b_api_decoy.model.parameters()])
    w_api_col5 = torch.cat([p.detach().reshape(-1) for p in b_api_col5.model.parameters()])
    assert torch.allclose(w_api_decoy, w_api_direct, rtol=0.0, atol=1e-7)
    assert float(torch.max(torch.abs(w_api_col5 - w_api_direct))) > 1e-4

    # 4. gene_mask obeys the exact same direct-before-alias precedence
    srcs_aliased = [
        SourceTable(name, name, targets_aliased, deltas[name], n_cells, basal, avail)
        for name in ("S1", "S2")
    ]
    gm_aliased = gene_mask(avail, basal, srcs_aliased, "OLD_G002", gpos, own_alias={"OLD_G002": "G002"})
    assert not bool(gm_aliased[2]) and bool(gm_aliased[0]) and bool(gm_aliased[3])
    gm_on_axis = gene_mask(avail, basal, srcs_direct, "G001", gpos, own_alias={"G001": "G005"})
    assert not bool(gm_on_axis[1]) and bool(gm_on_axis[5])


def test_standalone_build_library_table_control_row_alignment() -> None:
    """Verify LibraryTable.row strips control rows and stays aligned with LibraryTable.targets (kills O9)."""
    rng = np.random.default_rng(9001)
    n_genes = 20
    gate = np.ones(n_genes, dtype=bool)
    basal = np.full(n_genes, 40.0, dtype=np.float64)
    avail = np.ones(n_genes, dtype=bool)

    for targets in (
        ["Non-Targeting", "G001", "G002", "G003"],
        ["G001", "non-targeting", "G002", "G003"],
    ):
        delta = rng.normal(0.0, 0.4, size=(len(targets), n_genes)).astype(np.float32)
        src = SourceTable("S_CTRL", "S_CTRL", targets, delta, np.full(len(targets), 100.0), basal, avail)
        lib = build_library_table(src, gate=gate, shrink=True, exact_frozen=True)
        assert lib.targets == ["G001", "G002", "G003"]
        assert lib.row.shape == (3, n_genes)
        assert lib.all_row.shape == (4, n_genes)
        for t in lib.targets:
            assert np.array_equal(lib.row[lib.idx[t]], lib.all_row[lib.all_idx[t]])
        ctrl_label = next(t for t in targets if t.lower() == "non-targeting")
        assert ctrl_label not in lib.idx
        assert ctrl_label in lib.all_idx
        assert not np.array_equal(lib.row[0], lib.all_row[lib.all_idx[ctrl_label]])


def test_standalone_own_alias_malformed_wrapped_json_raises(tmp_path: Path) -> None:
    """Verify N3: malformed wrapped alias JSON (non-dict 'map' or non-string values) raises ValueError."""
    bad_payloads = (
        ("null_map", {"map": None}),
        ("list_map", {"map": []}),
        ("str_map", {"map": "x"}),
        ("nested_non_map", {"Map": {}}),
        ("top_level_list", ["OLD_G002", "G002"]),
    )
    for tag, payload in bad_payloads:
        p = tmp_path / f"bad_alias_{tag}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            _load_own_alias_file(p)

    # Valid wrapped (with extra metadata), flat, and empty alias JSON files still load cleanly
    ok_wrapped = tmp_path / "ok_wrapped.json"
    ok_wrapped.write_text(json.dumps({"map": {"OLD_G002": "G002"}, "n_mapped": 1}), encoding="utf-8")
    assert _load_own_alias_file(ok_wrapped) == {"OLD_G002": "G002"}

    ok_empty_wrapped = tmp_path / "ok_empty_wrapped.json"
    ok_empty_wrapped.write_text(json.dumps({"map": {}}), encoding="utf-8")
    assert _load_own_alias_file(ok_empty_wrapped) == {}

    ok_flat = tmp_path / "ok_flat.json"
    ok_flat.write_text(json.dumps({"OLD_G002": "G002"}), encoding="utf-8")
    assert _load_own_alias_file(ok_flat) == {"OLD_G002": "G002"}

    # Confirm `tether fit --own-alias` surfaces ValueError on malformed wrapped JSON
    genes = [f"G{i:03d}" for i in range(8)]
    gate = np.ones(len(genes), dtype=bool)
    basal = np.full(len(genes), 50.0, dtype=np.float64)
    avail = np.ones(len(genes), dtype=bool)
    delta = np.zeros((2, len(genes)), dtype=np.float32)
    n_cells = np.full(2, 50.0, dtype=np.float64)
    entries = []
    for name in ("S1", "S2"):
        sp_p = tmp_path / f"{name}.archive"
        with open(sp_p, "wb") as fh:
            np.savez(fh, targets=np.asarray(["G000", "G001"], dtype=object), delta=delta, n_cells=n_cells, basal=basal, avail=avail)
        entries.append({"name": name, "study": name, "path": str(sp_p)})
    man_p = tmp_path / "man.json"
    man_p.write_text(json.dumps({"sources": entries}), encoding="utf-8")
    ctrl_p = tmp_path / "ctrl.archive"
    with open(ctrl_p, "wb") as fh:
        np.savez(fh, basal=basal, genes=np.asarray(genes, dtype=object), gate=gate)
    for tag in ("null_map", "list_map", "str_map"):
        with pytest.raises(ValueError, match="key 'map'"):
            cli_main([
                "fit",
                "--sources", str(man_p),
                "--controls", str(ctrl_p),
                "--own-alias", str(tmp_path / f"bad_alias_{tag}.json"),
                "--epochs", "1",
                "--out", str(tmp_path / f"out_{tag}.ckpt"),
            ])

