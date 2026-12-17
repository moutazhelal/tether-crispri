# DOME Machine-Learning Validation Checklist (`Walsh et al. 2021`)

Structured mapping of Walsh et al.'s 21 DOME recommendations for supervised machine learning validation in biology (*Nature Methods* **18**:1122–1127, 2021; `10.1038/s41592-021-01205-4`) onto **`CPOOL`**, **`Tether-v1` (`A3`)**, and **`Tether-v2` (`V`)**, updated on **16 December 2026** to include completed blind 10x evaluation **`PUB-E03-THP1` (`https://osf.io/7nf9v`)**.

---

## 1. Data (`D1`–`D6`)

| ID | DOME Item | Study Design & Implementation Fact |
|---|---|---|
| **D1** | **Provenance** | Human CRISPRi Perturb-seq / CROP-seq / Parse screens: `12` base pseudobulk source screens (`HCT116`, `HEK293T`, `K562`, `RPE1`, `HepG2`, `Jurkat`, `KOLF`, `H1`, `H1R`, `CD4_Rest`, `CD4_8h`, `CD4_48h`) + `3` extended screens in `V` (`VIP` K562, `DLD1`, `TELO` teloHAEC), two completed independent blind screens (`PUB-E03-FB` Parse HCASMC `n = 971`; `PUB-E03-THP1` 10x THP-1 + LPS `n = 563`), and pending blind final contexts `D/E/F` (`3 × 300`). Full accessions and upstream licences are listed in `DATA_ACCESSIONS.md`. |
| **D2** | **Dataset splits** | Strict leave-one-study-out outer development folds (`5` evaluation studies / `6` families: `Orion` [`HCT116`, `HEK293T`], `Replogle` [`K562`; `RPE1` held out for selection gate `R8`], `KOLF`, `H1` [`H1`+`H1R`], `CD4` [`Rest`, `8h`, `48h`]; `Nadig` [`HepG2`, `Jurkat`] source-only), plus two independent blind external tests (`PUB-E03-FB`, `PUB-E03-THP1`) and pending `D/E/F`. |
| **D3** | **Redundancy & leakage control** | Whole-study exclusion (`Orion` holds out both lines; `Replogle` holds out `K562`, `RPE1`, and `VIP`; `H1` holds out `H1` + `H1R`); target's own knocked-down gene excluded from evaluation mask `G(c, t)` and from `V`'s training loss (`--exclude-own`); `11,961`-gene `A/B/C` validation-control union `5`-CPM gate disclosed; `PUB-E03-THP1` prior exposures logged under Foreknowledge Option 5 before count access. |
| **D4** | **Control-pool & replicate independence** | Disjoint input vs assessment control pools enforced where applicable (`PUB-E03-FB`, `PUB-E03-THP1` Step 4 `C_in` vs Step 6 truth); shared-control bias audited directly on development splits. Split-half cell divisions are treated strictly as technical duplicates, never biological replicates. |
| **D5** | **Preprocessing & missing values** | Pooled counts normalized to `CPM` over the `18,533`-gene HGNC axis with `+2 CPM` floor (`log2((CPM_pert + 2) / (CPM_ctrl + 2))`; `CD4` published `DESeq2` LFCs); evaluation gene mask `G(c, t)` requires availability in destination and `>= 1` source, destination control `CPM >= 5.0`, target's own gene excluded, `|G(c, t)| >= 10`, and `>= 20` perturbed cells (`CD4` exempt). Unmeasured entries carry explicit availability mask `avail`. |
| **D6** | **Data availability** | Public accessions and DOIs for every training and blind dataset appear in `DATA_ACCESSIONS.md`. Non-commercial and unstated-licence raw screens are not redistributed; unreleased Arc `D/E/F` profiles stay confidential. |

---

## 2. Optimization (`O1`–`O5`)

| ID | DOME Item | Study Design & Implementation Fact |
|---|---|---|
| **O1** | **Algorithm & loss function** | Two-part effect predictor `y_hat = b * s(t) + a * rho * shrink(r_hat(c, t), w(t))`. `CPOOL` uses non-learned shrinkage pooling; `Tether-v1` (`A3`, cosine + magnitude loss) and `Tether-v2` (`V`, `WMSE-pb` loss with `--exclude-own`) add a pointwise 3-layer bounded MLP (`11 -> 64 -> 64 -> 2`, `5,058` params, GELU, `0` attention heads). In `V`, the MLP residual stays on the `12` base screens while `(s, rho, w)` expand to `15` screens. |
| **O2** | **Regularization & shrinkage** | `Adam(lr = 2e-3)`, `6` epochs, zero dropout / weight decay / gradient clipping; regularization derives from bounded output heads (`gain in [0.80, 1.25]`, `resid in [-0.10, +0.10]`, zero-initialized output layer), post-denoiser Stouffer-`z^2` shrinkage (a small `(kappa, w_0)` grid with RMS preservation), and scalar amplitude calibration `a` (`b = 1`). |
| **O3** | **Hyperparameter tuning & nested validation** | Strict study-held-out nested selection minimizing `1 / L_B1a`-weighted `WMSE-pb` across remaining families (`matched` objective). Frozen all-data `A3` (`opt = 7`, `a = 0.990300`) and `V` (`opt = 7`, `a = 1.327769`) use the identical rule over all `6` families. |
| **O4** | **Selection-bias & multiplicity accounting** | All explored development arms are disclosed in the registry and manuscript supplement; `V` required clearing strict folds plus sealed selection gate `R8` (`RPE1`) prior to freeze. Blind tests use pre-registered fixed-sequence / separate-family rules (`PUB-E03-THP1` evaluates Families `P`, `A3`, and `V` separately with `98.33%` Bonferroni bounds on root `B1a` tests, never combining families). |
| **O5** | **Overfitting & amplitude diagnostics** | Plain-MSE non-inferiority guard (`R6`), destination-blind twins (`T0`, `V-blind`), paired-state probes, permuted-control checks, and oracle amplitude slopes (`m*`) directly separate directional transfer from cross-lab amplitude mismatch. |

---

## 3. Model (`M1`–`M4`)

| ID | DOME Item | Study Design & Implementation Fact |
|---|---|---|
| **M1** | **Interpretability vs black-box decomposition** | Additive decomposition isolates non-learned calibrated shrinkage pooling (`CPOOL`) from the `5,058`-parameter neural residual (`r_hat`). Ablations across development, `FB`, and `THP-1` show amplitude calibration accounts for most of the gain over `B1a`, while passive destination controls contribute negligibly. |
| **M2** | **Output type** | Deterministic pseudobulk `log2FC` regression (`R^18533`). Optional synthetic single-cell count emission is audited separately and shown to degrade gene-level marginals (`-4.088` `H1` replicate-gap units), so distributional fidelity is explicitly not claimed. |
| **M3** | **Execution time & hardware cost** | `V` freeze path = `525.4 s` (`8.8 min`) on 1 consumer GPU (`12.1–20.0 GiB` RAM); `A3` freeze path = `217.6 s`; strict outer fold fit = `221.4 s` (`12.1 GiB` peak RSS). Standalone toy benchmark runs on CPU in `< 10 s`. |
| **M4** | **Software environment & repeatability** | Standalone `environment.yml` and `pyproject.toml` provided here; a fresh-operator reproduction of one strict outer fold (`Vb_out_HCT116`, development) matched bitwise (`0.0`) across all 20 output arrays and weight tensors, and `PUB-E03-THP1` dual clean-room scoring (confirmatory blind test) matched bit-for-bit (`0.0`). |

---

## 4. Evaluation (`E1`–`E6`)

| ID | DOME Item | Study Design & Implementation Fact |
|---|---|---|
| **E1** | **Evaluation method & independent tests** | Three-tier design: (1) grouped leave-one-study-out development (`5` studies / `6` families); (2) completed blind Parse screen `PUB-E03-FB` (`osf.io/ysm5p`, `n = 971`); (3) completed blind 10x screen `PUB-E03-THP1` (`osf.io/7nf9v`, `n = 563`, Updates #1–#4 pre-count, Update #5 predictions lock pre-truth); plus pending blind `D/E/F` (`osf.io/fum8c`, `osf.io/a5gsy`). |
| **E2** | **Performance measures & metric calibration** | Primary metric: `WMSE-pb` (`2%` practical margin on root `B1a` and `T2-V` tests); paired with plain `MSE` (mandatory metric-disagreement / no-uniform-gain rule whenever signs disagree), `DE AUPRC`, `DE` sign accuracy, Hallmark shortlist precision, and split-half `DRF` flagging noise-limited screens (`DRF < 0.20`). |
| **E3** | **Baselines & public comparators** | Simple baselines (`B0`, `PM`, `B1a`, `B1b`, `B1c`, nested ridge `B2`/`B2w`, `CPOOL`), equal-information retrained deep models (`PIE`, `TxPert` under both calibration readings), neutral shrinkage peers (`CAI`, `EB_ash`, `EB_JS`, `RE_IVW`, `Rhaister_OLS`), and adapted Tan cross-validated shrinkage rules (reported neutrally with feature-space caveat). |
| **E4** | **Confidence intervals & unit of inference** | Paired target-resampling bootstrap within each context (`10,000` draws on blind tests, `2,000` on dev), `98.33%` Bonferroni root bounds on `THP-1`, and per-context statements without pooling studies. |
| **E5** | **Negative, null & failure reporting** | All negative/refuted/boundary outcomes reported prominently: `THP-1` `T2-V` refuted on `WMSE-pb` (`-3.81%` conf., opposite `+18.88%` plain MSE, expl.), `CPOOL`/`A3` inconclusive vs `PM` on `THP-1`, negative split-half `DRF` across non-`H1` development screens and `THP-1` (`-0.376`, expl.), non-estimable `S4`, cross-study conformal miscoverage (`28.8%`–`74.6%`, expl., below `83.3%` cap), below-chance `THP-1` `DE` sign accuracy (`V` `34.8%`, expl.), null passive-control shifts (`0.0007–0.0036`, dev), symmetric-weight reversal, count-emitter marginal loss, and two disclosed frozen implementation defects (`r775:101`, `r791`). |
| **E6** | **Availability of code, summaries & source data** | Standalone code (`src/tether/`), leak-stripped `data/public_numbers.yaml` (`2,340` entries), `19` figure source-data CSVs, SHA-256-pinned `THP-1` summary JSONs, and plotting script (`figures/plot_thp1_figure.py`) included in this repository (public release & Zenodo DOI pending final author `Fork A6` sign-off). |
