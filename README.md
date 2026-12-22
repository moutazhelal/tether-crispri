<div align="center">

<img src="docs/assets/banner.svg" alt="tether-crispri: Calibrated Shrinkage Pooling and Transfer Boundaries for Zero-Shot CRISPRi Perturbation Prediction" width="100%">

<br><br>

[![CI](https://img.shields.io/github/actions/workflow/status/moutazhelal/tether-crispri/ci.yml?style=flat-square&label=CI&color=3E7C6B)](https://github.com/moutazhelal/tether-crispri/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-2B5C7A?style=flat-square&logo=python&logoColor=white)
![Version](https://img.shields.io/badge/version-1.0.0-6A7885?style=flat-square)
![Status](https://img.shields.io/badge/status-bioRxiv%20v1-B5853E?style=flat-square)
[![Code License: MIT](https://img.shields.io/badge/code-MIT-3E7C6B?style=flat-square)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-6A7885?style=flat-square)](LICENSE-DATA-CC-BY-4.0.txt)

[Overview](#overview) · [Scope](#scientific-scope) · [Results](#headline-empirical-summary) · [Quickstart](#quickstart) · [CLI Usage](#cli-usage) · [Layout](#repository-layout) · [Glossary & OSF Concordance](#glossary--osf-protocol-concordance) · [AI Disclosure](#ai-assistance-disclosure) · [Citation](#citation)

</div>

---

> [!NOTE]
> **Release scope (`v1.0.0`):** This repository accompanies the `bioRxiv v1` preprint. It provides the standalone Python package, boundary-diagnostics toolkit, a curated manuscript summary (`data/manuscript_summary.yaml`), `17` figure source-data CSV tables, and `4` SHA-256-pinned summary JSON files from the blind stimulated THP-1 macrophage evaluation. **No trained `.pt` checkpoints, raw `.h5ad` single-cell matrices, or unreleased final-test files are bundled here.**

> **Preprint:** Helal, M. & Riedel, A. *Calibrated Shrinkage Pooling and Transfer Boundaries for Zero-Shot CRISPRi Perturbation Prediction* (bioRxiv preprint, 2026).

---

## Overview

`tether-crispri` predicts **pseudobulk `log2` fold changes (`log2FC`)** for CRISPR interference (CRISPRi) knockdowns in an unperturbed cell type, predicting only **targets profiled in at least one reference screen**.

We combined statistical shrinkage with response calibration in a non-neural method we call **calibrated shrinkage pooling (`CPOOL`)**, which down-weights genes with inconsistent responses across studies while preserving overall response strength. To test whether learning adds value, we extended `CPOOL` with a compact bounded neural network (**`Tether`**). We evaluate two versions, **`Tether-v1`** and **`Tether-v2`**, built on the same three-layer pointwise multilayer perceptron (MLP) architecture (`11 -> 64 -> 64 -> 2`, `5,058` parameters) with separate networks trained on the **12 core reference screens** (`HCT116`, `HEK293T`, `K562`, `hTERT-RPE1`, `HepG2`, `Jurkat`, `KOLF2.1J`, `H1`, `H1R`, and three primary human `CD4+` T-cell states). `Tether-v1` optimizes cosine and magnitude loss (including the knocked-down gene) and pools the 12 core screens; `Tether-v2` optimizes response-weighted pseudobulk mean squared error (`WMSE-pb`, excluding the knocked-down gene) and expands only the pooling and shrinkage library to **15 screens** by adding **3 additional public screens** (`VIPerturb K562`, `DLD-1`, and `teloHAEC`). See [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md) for every dataset, DOI, accession, and upstream licence.

<p align="center">
  <img src="docs/assets/figure1_overview.png" alt="Study design, 15-screen CRISPRi library, CPOOL calibrated shrinkage pooling, and Tether-v1/v2 architecture (Paper Figure 1)" width="98%">
</p>
<p align="center">
  <em><strong>Figure 1 (preprint overview).</strong> Zero-shot CRISPRi transfer task, 15-screen reference library and grouped leave-study-out folds, calibrated shrinkage pooling (<code>CPOOL</code>) and bounded residual MLP extensions (<code>Tether-v1</code> / <code>Tether-v2</code>), and independent blind cohort evaluations.</em>
</p>

| CLI `--mode` | Paper Name | Role | Reference Pool | Trained Weights Required? | Description |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `cpool` | `CPOOL` / `CPOOL-15` | **Non-neural pooling method** | 12 core (or 15 / user manifest) | No | Calibrated Stouffer-`Z` shrinkage pooling (`0` learned neural weights) |
| `cpool-open` | `CPOOL` (open-licence) | Open-licence-only variant | Manifest entries with `license_tier="open"` | No | Filters pooling sources to entries explicitly tagged `"open"` (see [REPRODUCING.md](REPRODUCING.md)) |
| `v1` | `Tether-v1` | Learned extension (v1) | 12 core | Yes (`Vb_all.pt`, not bundled) | Bounded 3-layer MLP (`cosine + magnitude` loss, target gene included) + 12-screen pool |
| `v2` | `Tether-v2` | Learned extension (v2) | 12 core (MLP) + 3 additional (pool = 15) | Yes (`wmse_on_all.pt`, not bundled) | Separate bounded 3-layer MLP (`WMSE-pb` loss, target gene excluded) + 15-screen pool |

*Note on checkpoints:* Trained `.pt` files are **not** bundled here. Reproduce them locally with `tether fit` (see [REPRODUCING.md](REPRODUCING.md)); a separate archive of pretrained weights is planned under `CC BY-NC-SA 4.0` pending upstream licence checks (see [LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt](LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt)).

---

## Scientific Scope

> [!IMPORTANT]
> **Read before interpreting or reusing predictions:**
> - **Profiled targets only:** Predictions cover only targets profiled in at least one reference screen; targets absent from every reference screen are returned as zeros (recorded in `missing_targets`).
> - **No pooling across cell types:** Every blind cohort is evaluated separately; no population-level claims across untested cell types are made.
> - **Pseudobulk `log2FC` by default:** Synthetic single-cell count generation worsened 50-PC multivariate single-cell distributional fidelity in `H1` (`-4.088` control-to-replicate MMD gap units vs shifted real controls; `-3.120` even at the true perturbation mean).

### Pre-Registered Protocols (Open Science Framework, OSF)

All four pre-registered study protocols are archived on OSF Registries and scheduled to be made public upon bioRxiv v1 release. A third blind evaluation on unreleased Arc Virtual Cell Challenge 2026 final contexts (`D`, `E`, `F`) awaits public data release and is planned for version 2 of the preprint (zero `D/E/F` identities, profiles, or outcomes exist in this repository).

| Cohort / Scope | OSF Link | Status |
| :--- | :--- | :--- |
| Blind Parse HCASMC (`n = 971` targets; pre-registered primary tests for `Tether-v1`) | [osf.io/ysm5p](https://osf.io/ysm5p) | Completed (public at bioRxiv v1 release) |
| Blind 10x stimulated THP-1 macrophages (`n = 563` targets; 3 separately pre-registered primary test families for `CPOOL`, `Tether-v1`, `Tether-v2`) | [osf.io/7nf9v](https://osf.io/7nf9v) | Completed (public at bioRxiv v1 release) |
| Pending blind Arc final contexts (`D`, `E`, `F` — `Tether-v1`) | [osf.io/fum8c](https://osf.io/fum8c) | Pending Arc data release (public at bioRxiv v1 release) |
| Pending blind Arc final contexts (`D`, `E`, `F` — `Tether-v2`) | [osf.io/a5gsy](https://osf.io/a5gsy) | Pending Arc data release (public at bioRxiv v1 release) |

---

## Headline Empirical Summary

* **Sign convention:** Percentages report **relative loss reduction** `d_rel = 1 - L_model / L_comparator` (**`+` = lower error than comparator; `-` = higher error**).
* **Baselines:** `MeanPool` (equal-weight reference average), `NoChange` (zero-change prediction), `PanelMean` (average response across all targets in the evaluated screen), `Ridge` (weighted ridge regression on the same pointwise features), and published neural predictors `PIE` and `TxPert`.

| Cohort | Evaluation Tier | `WMSE-pb` vs `MeanPool` | Plain `MSE` vs `MeanPool` | Key Transfer Boundary / Finding |
| :--- | :--- | :---: | :---: | :--- |
| **Grouped cross-validation** (5 studies / 6 cell families: `HCT116`, `HEK293T`, `K562`, `KOLF2.1J`, `H1`, `CD4+`) | Development (inspected) | `CPOOL` `+7.3%`, `Tether-v1` `+7.7%`, `Tether-v2` `+9.2%` `[8.6%, 9.9%]` | `CPOOL` `+27.5%`, `Tether-v1` `+26.9%`, `Tether-v2` `+27.3%` | Negative split-half `DRF` in every non-`H1` screen with single-cell counts (`-0.127` to `-0.211`); passive control effects `<= 0.22` pp vs `13.7` pp for target identity; retrospective multipliers `0.53–2.02` |
| **HCASMC** (Parse split-pool, `n = 971` targets) | Blind Cohort 1 (pre-registered primary: `Tether-v1` only) | `Tether-v1` `+12.8%` `[10.8%, 15.2%]` (**Supported**; also beat `Ridge` `+14.5%` and `PIE` `+17.1%`); additional: `CPOOL` `+13.1%`, `Tether-v2` `+13.9%`, `CPOOL-15` `+13.82%`, `PanelMean` `+13.30%`, `NoChange` `+11.71%` | `Tether-v1` `+34.9%` (additional) | Predicting the shared mean `s(t)` alone reached `+13.46%`; `Tether-v1` vs `CPOOL` `-0.41%`; `Tether-v2` vs `CPOOL-15` `+0.09%`; split-half `DRF = -0.254`; retrospective residual amplitude `a* = 0.433` (`Tether-v1`; `0.44x` frozen); `3.28x` cross-study residual spread |
| **Stimulated THP-1 macrophages** (10x 3' + 3 h LPS, `n = 563` targets, median `n_eff = 2,799.1`) | Blind Cohort 2 (3 separately pre-registered primary test families) | `CPOOL` `+3.47%`, `Tether-v1` `+3.33%`, `Tether-v2` `+4.27%` (all **Supported** vs `MeanPool` & `NoChange`) | `CPOOL` `+12.08%`, `Tether-v1` `+11.36%`, `Tether-v2` `+12.71%` (pre-registered secondary) | Only `Tether-v2` beat `PanelMean` (`+0.99%`) & `Tether-v1` (`+0.98%`, `0%` margin); **`Tether-v2` vs `Ridge` `-3.81%` Refuted on `WMSE-pb` vs `+18.88%` on plain `MSE` (no uniform gain)**; split-half `DRF = -0.376`; empirical 90% coverage `28.8%–74.6%` (below `83.3%` `5/6` finite-rank reference); DE sign accuracy `< 50%` (`Tether-v2` `34.8%`) |

---

## Quickstart

### 1. Clone and Install

```bash
git clone https://github.com/moutazhelal/tether-crispri.git
cd tether-crispri

# Option A: Conda / Mamba
mamba env create -f environment.yml
conda activate tether-crispri
pip install --no-deps -e ".[dev]"

# Option B: pip in an existing Python >= 3.10 environment (CI tests 3.11 and 3.12)
pip install -e ".[dev]"
```

### 2. Run Offline Verification Checks

Every command below runs on **CPU** in seconds with **zero external data downloads**:

```bash
# Run the full standalone unit, guard, and diagnostics test suite
pytest -q tests

# Run the self-contained synthetic benchmark & diagnostics demo (< 10 s on CPU)
python3 examples/run_toy_benchmark.py

# Reproduce the blind THP-1 3-panel figure (Fig. 3; verifies all 4 SHA-256 hashes first)
# Writes figures/out/figure_thp1.{svg,pdf,png}
python3 figures/plot_thp1_figure.py

# Run the automated confidentiality, leak, path, and hygiene audit
python3 scripts/audit_public_release.py
```

<details>
<summary>Preview reproduced Figure 3 generated offline by <code>python3 figures/plot_thp1_figure.py</code></summary>

<p align="center">
  <img src="docs/assets/figure3_thp1_preview.png" alt="Blind 10x CRISPRi evaluation on stimulated THP-1 macrophages (Figure 3)" width="96%">
</p>
<p align="center">
  <em>Generated directly from the 4 SHA-256-pinned JSON files in <code>data/thp1_step6_results/</code> on CPU in ~2 s.</em>
</p>

</details>

---

## CLI Usage

Download the public Perturb-seq screens from [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md) and align them onto the canonical `18,533`-gene HGNC (HUGO Gene Nomenclature Committee) axis. Exact manifest JSON and `.npz` archive key schemas are documented in [REPRODUCING.md](REPRODUCING.md).

```bash
# Non-neural baseline: calibrated shrinkage pooling (no trained checkpoint needed)
tether predict \
  --mode cpool \
  --sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --controls target_controls.npz \
  --targets target_list.txt \
  --out preds_cpool.npz
```

<details>
<summary>Show <code>Tether-v1</code>, <code>Tether-v2</code>, <code>cpool-open</code>, and <code>tether fit</code> commands</summary>

```bash
# Open-licence-only pooling (uses only manifest entries with "license_tier": "open")
tether predict \
  --mode cpool-open \
  --sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --controls target_controls.npz \
  --targets target_list.txt \
  --out preds_cpool_open.npz

# Tether-v1 (12-screen MLP residual + 12-screen shrinkage pool)
tether predict \
  --mode v1 \
  --sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --checkpoint Vb_all.pt \
  --controls target_controls.npz \
  --targets target_list.txt \
  --out preds_v1.npz

# Tether-v2 (12-screen MLP residual + 15-screen shrinkage pool)
tether predict \
  --mode v2 \
  --sources manifest_15_sources.json \
  --corrector-sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --checkpoint wmse_on_all.pt \
  --controls target_controls.npz \
  --targets target_list.txt \
  --out preds_v2.npz

# Fit a bounded residual corrector (supply --genes or --controls providing 'genes')
tether fit \
  --sources manifest_12_sources.json \
  --genes genes_18533.txt \
  --gate union_5cpm_gate.npy \
  --train-loss wmse \
  --exclude-own \
  --own-alias hgnc_own_gene_map.json \
  --device cuda \
  --seed 0 \
  --out wmse_on_all.pt
```

See [REPRODUCING.md](REPRODUCING.md) for manifest JSON / `.npz` schemas, `"added": true` alternative for `v2`, `license_tier` caveats, `--apply-sd-floor`, and the other CLI subcommands (`calibrate-pilot`, `score`, `smoke-test`).

</details>

---

## Repository Layout

```text
tether-crispri/
├── src/tether/
│   ├── pool.py                 # Counts/delta/GWPS loaders, 5-CPM union gate, Stouffer-Z shrinkage, CPOOL
│   ├── corrector.py            # 11 -> 64 -> 64 -> 2 (5,058-param) bounded MLP denoiser & checkpoint I/O
│   ├── calibrate.py            # Inverse-MeanPool-loss nested/global calibration, holdout rules, pilot scale
│   ├── predict.py              # End-to-end CPOOL / cpool-open / Tether-v1 / Tether-v2 prediction & toy bench
│   ├── score.py                # WMSE-pb, plain MSE, NMAE, Direction REACH@90%, split-half DRF
│   ├── diagnostics.py          # Paired target bootstrap (95% & Bonferroni), metric disagreement, m*, finite-rank ref, DE sign
│   └── cli.py                  # CLI: `predict`, `fit`, `calibrate-pilot`, `score`, `smoke-test`
├── tests/                      # Standalone unit, guard, and diagnostics tests
├── examples/
│   └── run_toy_benchmark.py    # Fast CPU demo exercising MeanPool, CPOOL, Tether-v1, scoring, and diagnostics
├── docs/
│   └── assets/                 # Palette-matched README banner (SVG), Paper Fig. 1 overview, and Fig. 3 preview
├── figures/
│   └── plot_thp1_figure.py     # SHA-256-verified standalone generator for the blind THP-1 3-panel figure (Fig. 3)
├── data/
│   ├── manuscript_summary.yaml # Curated summary of verified bioRxiv v1 manuscript metrics
│   ├── figure_source_data/     # 17 figure source-data summary CSV tables
│   └── thp1_step6_results/     # 4 SHA-256-pinned public THP-1 unblinded scoring JSONs (zero raw counts)
├── scripts/
│   └── audit_public_release.py # Automated zero-leak, zero-credential, and hygiene gate
├── .github/workflows/ci.yml    # GitHub Actions CI (Python 3.11 & 3.12)
├── environment.yml             # Standalone Conda/Mamba environment specification
├── pyproject.toml              # Package metadata and `tether` CLI entry point
├── CITATION.cff / .zenodo.json # Machine-readable citation and Zenodo release metadata (v1.0.0)
├── LICENSE                     # MIT License (Python code, tests, and scripts)
├── LICENSE-DATA-CC-BY-4.0.txt  # CC BY 4.0 licence for original summary data in `data/`
└── LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt  # CC BY-NC-SA 4.0 licence for planned future weights deposit
```

### Documentation Map

| File | Contents |
| :--- | :--- |
| [REPRODUCING.md](REPRODUCING.md) | Step-by-step reproduction guide, input manifest / `.npz` schemas, and all 5 CLI subcommands |
| [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md) | All 15 public reference screens & blind cohorts with paper DOIs, accessions, cell types, and upstream licences |
| [PARITY_AND_LIMITATIONS.md](PARITY_AND_LIMITATIONS.md) | Audited numerical parity vs frozen publication runs and explicit unchecked boundaries |
| [DOME_CHECKLIST.md](DOME_CHECKLIST.md) | Walsh et al. (2021) 21-item DOME (Data, Optimization, Model, Evaluation) ML checklist |

---

## Parity & Excluded Assets

- **Verified non-D/E/F numerical parity:** All `3` raw source-format loaders (`counts`, `delta`, and Replogle `GWPS` `.h5ad`) across all `15` public screens, the `11,961`-gene union `5`-CPM gate, `MeanPool`, and `CPOOL` reproduce the frozen publication pipeline bit-for-bit (`0.0`). `Tether-v1` (`4.77e-7`) and `Tether-v2` (`7.15e-7`) match on `HCASMC` within float32 rounding, and a single-run GPU API refit of `Tether-v2` with an explicit HGNC alias map reproduced all `5,058` parameters bit-for-bit (`0.0`). See [PARITY_AND_LIMITATIONS.md](PARITY_AND_LIMITATIONS.md) for full details and unchecked boundaries.
- **Explicitly excluded from this repository:** Unreleased Arc VCC 2026 final test data (`D`, `E`, `F`), frozen `.npz` prediction archives containing `D/E/F` control profiles, archived competition `.vcc` files, pre-trained `.pt` checkpoints, third-party model weights (`PIE`, `TxPert`), and raw third-party Perturb-seq `.h5ad` files.

---

## Glossary & OSF Protocol Concordance

To keep code and documentation readable while preserving exact traceability to the archived OSF pre-registered protocols (`https://osf.io/ysm5p`, `https://osf.io/7nf9v`, `https://osf.io/fum8c`, `https://osf.io/a5gsy`), the table below maps publication names to OSF protocol identifiers (matching Supplementary Table S10):

| Publication Name | OSF Protocol ID | Meaning |
| :--- | :--- | :--- |
| **`CPOOL` / `CPOOL-15`** | `CPOOL`, `Family P`, `CPOOL-15` | Calibrated Stouffer-`Z` shrinkage pooling over the 12 core (`CPOOL`) or all 15 (`CPOOL-15`) reference screens without a neural network. |
| **`Tether-v1`** | `A3` / `Family A3` | 12-screen bounded 3-layer MLP (`cosine + magnitude` loss) + 12-screen calibrated shrinkage pool. |
| **`Tether-v2`** | `V` / `Family V` | Separate 12-screen bounded 3-layer MLP (`WMSE-pb` loss) + 15-screen calibrated shrinkage pool. |
| **`MeanPool`** | `B1a` | Equal-weight average of reference `log2` fold changes across screens covering the target. |
| **`Ridge`** | `B2w` | Weighted ridge regression fitted on the MLP's pointwise features with a cross-validated penalty. |
| **`PanelMean`** | `PM` | Target-blind screen average assigning every knockdown the mean response across all targets in that screen. |
| **`NoChange`** | `B0` | Zero-change baseline predicting `log2` fold change `= 0` for every gene. |
| **`HCASMC`** | `PUB-E03-FB` / `FB` | Blind Parse split-pool CRISPRi cohort (`n = 971` targets, `https://osf.io/ysm5p`). |
| **`THP-1`** | `PUB-E03-THP1` | Blind 10x 3' stimulated THP-1 macrophage CRISPRi cohort (`n = 563` targets, `https://osf.io/7nf9v`). |
| **`WMSE-pb` & plain `MSE`** | `WMSE-pb`, `MSE` | Response-weighted pseudobulk MSE (weighting genes by observed response magnitude, emphasizing genes with large observed deviations) and equal-weight MSE across all eligible genes. |
| **`DRF` & `n_eff`** | `DRF`, `n_eff` | Split-half dynamic-range fraction `1 - L(half_A, half_B) / L(PanelMean_B, half_B)` (`< 0.20` flags noise-limited screens); effective weighted gene count `1 / sum(w_g^2)`. |
| **`m*` / `a*`** | `m*`, `a*` | Retrospective outcome-fitted full-prediction multiplier (`m*`) or residual-only amplitude (`a*`, holding shared mean `s(t)` fixed); unavailable prospectively. |

---

## AI-Assistance Disclosure

The authors (Moutaz Helal and Angela Riedel) defined the research scope, scientific direction, and core framing of the study and made all methodological and interpretive decisions. AI assistants (Anthropic Claude, Google Gemini, and OpenAI) supported coding, data retrieval, unit testing, documentation, literature search, metadata verification, and manuscript editing. All AI-assisted outputs were validated by the authors through automated unit and guard tests, independent dual-implementation bitwise scoring parity checks, SHA-256 artifact provenance verification, primary-source citation checks, and full author review of all code, analyses, and text; the authors take full scientific responsibility for all content.

---

## Citation

Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff) (preprint and versioned Zenodo DOIs will be added upon public posting):

```bibtex
@article{helal2026tether,
  title   = {Calibrated Shrinkage Pooling and Transfer Boundaries for Zero-Shot CRISPRi Perturbation Prediction},
  author  = {Helal, Moutaz and Riedel, Angela},
  year    = {2026},
  journal = {bioRxiv},
  note    = {Preprint and versioned Zenodo software DOI pending release; code at https://github.com/moutazhelal/tether-crispri}
}
```

## Licences

- **Python code, tests, and scripts:** [MIT License](LICENSE) (Copyright © 2026 Moutaz Helal and Angela Riedel).
- **Original summary data & figure source CSVs (`data/`):** [CC BY 4.0](LICENSE-DATA-CC-BY-4.0.txt) (also the target licence for the preprint).
- **Planned future pre-trained checkpoints (not bundled here):** [CC BY-NC-SA 4.0](LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt), to be archived separately on Zenodo pending upstream licence checks.
- **Upstream third-party datasets:** Not redistributed here; see [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md).
