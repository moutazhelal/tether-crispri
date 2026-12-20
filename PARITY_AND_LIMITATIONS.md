# Numerical Parity & Open Verification Boundaries (`tether-crispri`)

This document states exactly what has been verified between the standalone `tether-crispri` package and the paper's frozen publication scripts, and lists every boundary that remains unchecked. Zero overclaims are made.

---

## 1. Verified Non-D/E/F Real-Data Parity Summary

All checks below ran strictly on public, non-D/E/F datasets (Arc VCC 2026 validation controls `A/B/C`, all `15` public source screens, frozen checkpoints `Vb_all.pt` / `wmse_on_all.pt`, and the completed blind Parse `HCASMC` cohort). Zero unreleased `D/E/F` files or competition archives were accessed.

| Component | Package Entry Point | Verified Parity vs Frozen Publication Runs |
|---|---|---|
| **Union `5`-CPM gene gate** | `tether.cpm_gate`, `tether.union_cpm_gate` | **Bit-exact (`0` diffs)** across `11,961` genes on validation `A/B/C` controls (`SHA-256 c898e1aa6ef01553…`) |
| **15-screen raw loaders (`counts`, `delta`, Replogle GWPS `.h5ad`)** | `tether.load_source_table`, `tether.load_gwps_table`, `tether.build_library_table` | **15/15 bit-exact (`0.0`)** on `avail` (availability mask), `y` (`log2FC`), `row` (centered residual), `scale`, and `sd` (robust MAD-based SD); `exact_frozen=True` preserves unfloored parity across `15` tiny-MAD genes (`SD < 1e-6`) |
| **Checkpoint loading & raw MLP rows** | `CorrectorBundle.load`, `predict_corrector` | **`<= 2.38e-6`** max abs diff (`Vb_all.pt` `1.91e-6`, `wmse_on_all.pt` `2.38e-6`) across `971` `HCASMC` targets (CPU vs frozen GPU float32 rounding) |
| **End-to-end `HCASMC` predictions (`971 × 18,533`)** | `tether.predict_context` | `0` `defined` diffs, `min_target_pearson_r >= 0.99999999999999`; `max_abs = 0.0` (`MeanPool`, `CPOOL`), `4.77e-7` (`Tether-v1`), `7.15e-7` (`Tether-v2`) |
| **Registry scoring parity** | `tether.score_predictions` | Matches `data/manuscript_summary.yaml` within `< 1e-6` (`1.01e-10` max abs diff across `6` `HCASMC` registry entries; exact `float64` on `CPOOL` vs `MeanPool`) |
| **CLI wiring (`tether predict`)** | `tether.cli` | **`0.0` bit-exact** vs Python API on a real 5-screen subset covering all 3 raw formats (`H1`, `H1R`, `HepG2`, `RPE1` GWPS, `DLD-1`) across `cpool`, `v1`, and `v2` |
| **Single-run GPU API refit (`Tether-v2` / `wmse_on_all`)** | `tether.fit_corrector` (GPU `RTX 4060 Ti`, PyTorch `2.11.0+cu128`, `seed=0`, explicit `own_alias=`) | **Bit-exact (`0.0`)** on `feat_mu`, `feat_sd`, and all `5,058` parameters (`HCASMC` `WMSE-pb` relative loss reduction `d_rel` diff `1.01e-8` percentage points [`pp`]) |
| **Single-run GPU API refit (`Tether-v1` / `Vb_all`)** | `tether.fit_corrector` (`cos`, `exclude_own=False`, `seed=0`) | **Not bit-exact:** `feat_mu`/`feat_sd` `0.0`, parameter `max_abs = 3.07e-6` (`cosine = 0.9999999999985`), `HCASMC` prediction `max_abs = 6.06e-5`, `WMSE-pb` `d_rel` diff `1.32e-7` pp |
| **New standalone `diagnostics.py` module** | `paired_target_bootstrap`, `evaluate_metric_agreement`, `oracle_amplitude_slope`, `conformal_study_cap`, `split_conformal_coverage`, `de_sign_accuracy` | Unit-tested on deterministic synthetic fixtures and exact mathematical identities (distinct from the frozen `THP-1` dual-implementation scorer, whose clean-room parity is `0.0` on `data/thp1_step6_results/results.json`) |

---

## 2. Explicit Open Verification Boundaries (Not Claimed Verified)

1. **CPU refit & repeat-run determinism:** Real-data refit parity was checked on one GPU (`seed=0`, single run, no PyTorch/cuDNN deterministic flags). **CPU training parity was not checked against real data at any scale** (CPU fits in `tests/` and `examples/` use synthetic cohorts only); multi-run GPU determinism was likewise not checked.
2. **12-screen CLI `tether fit` & HGNC alias map:** `tether fit` CLI vs Python API was verified bit-exact (`0.0`) on a 4-screen subset (`RPE1`, `HepG2`, `H1`, `H1R`), not a full 12-screen CLI run. By design, `tether fit` defaults `--own-alias` to `None` (issuing a `UserWarning` under `--exclude-own`); the CC0 HGNC alias map (`SHA-256 08df6617…`) is not shipped in this repository and must be supplied by the user to match frozen `wmse_on_all`.
3. **Precomputed control inputs:** `tether predict` and `tether fit` take a precomputed `--gate` array and precomputed target-cell controls archive (`basal`, `genes`[, `avail`]) rather than building them directly from raw single-cell `.h5ad` files inside the CLI.
4. **Full dev-fold calibration runner:** `fit_global_calibration`, `fit_nested_calibration`, and `exclude_holdout_sources` passed synthetic differential tests against the frozen calibration code, and `MODE_DEFAULT_CALIBRATION` constants match full-precision frozen values; full real-data recomputation of all-family dev fold stats via `fit_global_calibration` has not been run standalone.
5. **Disclosed frozen implementation edge cases (see manuscript Methods / Supplement):**
   - Frozen models used an unfloored median absolute deviation (MAD) gene dispersion estimate (`exact_frozen=True` warning-only default preserves frozen parity; pass `--apply-sd-floor` for new studies).
   - One non-primary inverse-variance pooling variant (not used by `CPOOL`, `Tether-v1`, or `Tether-v2`) omitted squaring in a denominator weight and is disclosed in the manuscript.
6. **Blind Arc `D/E/F` outcomes:** Remain unreleased and unopened pending official Arc Institute publication.
7. **Immutable `THP-1` evaluation summary digest (`data/thp1_step6_results/results.json`):** `results.json` (from the unblinded Step 6 evaluation phase) preserves its original OSF-hashed `"run_dir"` metadata field (no username, credential, or `D/E/F` linkage) and is explicitly allowlisted in `scripts/audit_public_release.py` so `figures/plot_thp1_figure.py` can verify the exact SHA-256 digest (`3196c3d4…`).
