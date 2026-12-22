# DOME Machine Learning Checklist (`tether-crispri`)

Following Walsh et al. (2021) *Nature Methods* (`10.1038/s41592-021-01205-4`), this checklist maps the 21 DOME (Data, Optimization, Model, Evaluation) items onto the bioRxiv v1 manuscript and this standalone repository (matching Supplementary Table S9).

---

## 1. Data (`D1`–`D6`)

| ID | DOME Item | Study Design & Implementation |
|---|---|---|
| **D1** | **Data provenance** | 15 public human CRISPRi Perturb-seq reference screens (12 core + 3 additional) plus 2 completed independent blind cohorts (`HCASMC`, `THP-1`) and 2 paired-state screens (`Astrocytes`, `WTC-11`); every accession, DOI, and upstream licence is listed in [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md). |
| **D2** | **Dataset splits** | Grouped leave-study-out cross-validation holds out 5 studies spanning 6 cell families (`HCT116` and `HEK293T` held out together for Orion; `VIPerturb K562` held out with Replogle `K562`; `H1`/`H1R` grouped; 3 `CD4+` T-cell states grouped). Nadig `HepG2` and `Jurkat` remained in training (with `HepG2` also serving as the shared validation and scaling screen in matched 12-screen retraining); `hTERT-RPE1` (`RPE1`) was held aside as an internal overfitting check before inclusion in the final 12-screen fit. |
| **D3** | **Data leakage & redundancy** | All perturbation responses from the evaluated cell type are withheld during prediction. `Tether-v2` excludes the directly knocked-down gene from training loss; `CellGemma` was excluded because its training data overlapped reference screens; matched 12-screen `PIE` and `TxPert` retraining controlled for data overlap. |
| **D4** | **Independent blind tests** | `HCASMC` (`n = 971`, Parse split-pool, `https://osf.io/ysm5p`) and stimulated `THP-1` macrophages (`n = 563`, 10x 3' + 3 h LPS, `https://osf.io/7nf9v`) separate input and assessment controls and were pre-registered before outcome access. Split-half cell splits measure technical reproducibility rather than biological replication. |
| **D5** | **Preprocessing & filtering** | HGNC gene alignment onto the `18,533`-gene axis, pseudobulk `log2((CPM_pert + 2) / (CPM_ctrl + 2))` fold changes (`DESeq2` estimates for `CD4+`), `5`-CPM union training gate (`11,961` genes from public validation contexts `A`, `B`, `C`), target-context `CPM >= 5` evaluation mask `G(c, t)` excluding the knocked-down gene, and explicit availability masks. |
| **D6** | **Data access & confidentiality** | Upstream Perturb-seq screens are reconstructed from public accessions ([DATA_ACCESSIONS.md](DATA_ACCESSIONS.md)). Unreleased Arc final contexts (`D`, `E`, `F`) remain confidential pending Arc release; zero `D/E/F` profiles or identities appear in this repository. |

---

## 2. Optimization (`O1`–`O5`)

| ID | DOME Item | Study Design & Implementation |
|---|---|---|
| **O1** | **Algorithm & objective** | Non-neural calibrated shrinkage pooling (`CPOOL`, 12 core; `CPOOL-15`, 15 screens) plus two learned extensions (`Tether-v1`, `Tether-v2`) training separate bounded 3-layer pointwise MLPs (`11 -> 64 -> 64 -> 2`, `5,058` params, GELU) on the 12 core screens (`cosine + magnitude` loss for `Tether-v1`; `WMSE-pb` loss excluding the knocked-down gene for `Tether-v2`, which keeps its 12-screen MLP and expands only the pooling and shrinkage library `s, rho, w` to 15 screens). |
| **O2** | **Regularization & bounds** | Identity initialization (zero output layer), bounded multiplicative gain `[0.80, 1.25]` and additive residual `[-0.10, +0.10]`, Adam (`lr = 0.002`, `6` epochs, batch `32`, `600` perturbations/context, `seed = 0`), no dropout/weight decay/gradient clipping; Stouffer-`Z` shrinkage preserves residual RMS. |
| **O3** | **Hyperparameter tuning** | Inner cross-validation fits exclude both outer held-out and calibration studies; `(κ, w_0)` selected from a compact grid and amplitude `a` fitted by inverse-`MeanPool`-loss (`1 / L_MeanPool`) family-weighted `WMSE-pb`. |
| **O4** | **Selection & multiplicity** | Development search history, internal `RPE1` check, separate blind test families (`CPOOL`, `Tether-v1`, `Tether-v2`), and Bonferroni `alpha/3` bounds on `THP-1` `MeanPool` tests document model selection and multiplicity. |
| **O5** | **Diagnostic fit checks** | Plain-MSE checks, control permutations, control-blind variants, paired cell-state screens (`Astrocytes`, `WTC-11`), panel-order invariance checks, and retrospective amplitude multipliers (`m*`) probe failure modes. |

---

## 3. Model (`M1`–`M4`)

| ID | DOME Item | Study Design & Implementation |
|---|---|---|
| **M1** | **Component decomposition** | Matched-pool comparisons (`Tether-v1` vs `CPOOL`, `Tether-v2` vs `CPOOL-15`) isolate calibrated shrinkage pooling from the `5,058`-parameter neural residual, showing calibration captures most of the gain over `MeanPool` while passive controls contribute `<= 0.22` percentage points. |
| **M2** | **Output type** | Deterministic pseudobulk `log2` fold changes (`R^18533`). Optional synthetic single-cell count emission worsened 50-PC multivariate single-cell distributional fidelity (`-4.088` MMD gap units in `H1` vs shifted real controls; `-3.120` at the true mean), so pseudobulk `log2FC` is the default output. |
| **M3** | **Execution time & cost** | Single workstation GPU (NVIDIA RTX 4060 Ti, 16 GB VRAM): standalone `Tether-v2` fitting = `525.4 s` (`Tether-v1` = `217.6 s`; full pipeline with ablations = `2,888 s`, `20.0 GiB` peak host RAM); fresh `HCT116` fold = `221.4 s` (`12.1 GiB`). Standalone toy benchmark runs on CPU in `< 10 s`. |
| **M4** | **Software environment & repeatability** | `environment.yml` and `pyproject.toml` pin dependencies; a fresh `HCT116` fold fit reproduced weights and predictions bitwise (`0.0`), and the two independent `THP-1` scoring implementations agreed bitwise (`0.0`). |

---

## 4. Evaluation (`E1`–`E6`)

| ID | DOME Item | Study Design & Implementation |
|---|---|---|
| **E1** | **Evaluation tiers** | (1) Grouped leave-study-out cross-validation (`5` studies / `6` families); (2) completed blind `HCASMC` evaluation (`https://osf.io/ysm5p`, `n = 971`); (3) completed blind stimulated `THP-1` evaluation (`https://osf.io/7nf9v`, `n = 563`); plus pending blind evaluation on unreleased Arc final contexts (`D`, `E`, `F`). |
| **E2** | **Metrics & pre-registered outcomes** | `WMSE-pb` governs pre-registered outcomes (`2%` practical margin for `MeanPool`, `Ridge`, and `PIE` primary comparisons; `0%` margin for `NoChange`, `PanelMean`, and `Tether-v2` vs `Tether-v1`), paired with plain `MSE`, `DE-AUPRC`, `DE` sign accuracy, MSigDB Hallmark ranking, and split-half `DRF` (`< 0.20` flags noise-limited screens). |
| **E3** | **Baselines & public comparators** | `NoChange`, `PanelMean`, `MeanPool`, `Ridge`, `CPOOL`, `CPOOL-15`, matched 12-screen retrained `PIE` and `TxPert` (under both restricted and multi-study calibration), alternative shrinkage methods (`CellularAI`, `EB-ash`, `EB-JS`, `RE-IVW`, unconstrained target-profile OLS), and adapted Tan et al. (2026) cross-validated shrinkage rules. |
| **E4** | **Uncertainty & unit of inference** | Paired target bootstrap within each blind cohort (`10,000` resamples), lower bounds of two-sided `98.33%` (`alpha/3`) Bonferroni bootstrap CIs across the three `THP-1` root `MeanPool` tests, and per-cohort reporting without pooling studies. |
| **E5** | **Negative & boundary reporting** | All negative, refuted, and boundary outcomes are reported prominently: `THP-1` `Tether-v2` vs `Ridge` refuted on `WMSE-pb` (`-3.81%`, opposite `+18.88%` plain `MSE` — no uniform gain), `CPOOL`/`Tether-v1` inconclusive vs `PanelMean` in `THP-1`, negative split-half `DRF` in non-`H1` screens (`-0.127` to `-0.376`), non-estimable same-depth half-B `NGC` in `THP-1`, cross-study empirical 90% interval miscoverage (`28.8%–74.6%`, below the `83.3%` `5/6` finite-rank reference), below-chance `THP-1` `DE` sign accuracy (`Tether-v2` `34.8%`), minimal passive-control sensitivity (`<= 0.22` pp vs `13.7` pp for target identity), symmetric-weight reversal, count-emitter 50-PC distributional distortion, and two disclosed frozen implementation edge cases ([PARITY_AND_LIMITATIONS.md](PARITY_AND_LIMITATIONS.md)). |
| **E6** | **Availability of code & data** | Standalone code (`src/tether/`, `MIT`), curated `data/manuscript_summary.yaml`, `17` figure source-data CSVs, SHA-256-pinned `THP-1` summary JSONs (`CC BY 4.0`), and plotting script (`figures/plot_thp1_figure.py`). Separate `CC BY-NC-SA 4.0` weights archive and Zenodo DOI are planned at public release. |
