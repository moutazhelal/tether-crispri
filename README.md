<div align="center">

# `tether-crispri`

**Calibrated Shrinkage Pooling (`CPOOL`) and Bounded Residual Transfer (`Tether-v1` / `Tether-v2`) for Zero-Shot CRISPRi Perturbation Prediction**

[![CI](https://github.com/moutazhelal/tether-crispri/actions/workflows/ci.yml/badge.svg)](https://github.com/moutazhelal/tether-crispri/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Version](https://img.shields.io/badge/version-1.0.0rc1-blue)
![Status](https://img.shields.io/badge/status-pre--release%20%28bioRxiv%20v1%20pending%29-orange)
[![Code License: MIT](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/data%20license-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA-CC-BY-4.0.txt)

[Overview](#overview) · [Scope](#scientific-scope) · [Results](#headline-empirical-summary) · [Quickstart](#quickstart) · [CLI Usage](#cli-usage) · [Layout](#repository-layout) · [Glossary](#glossary) · [AI Disclosure](#ai-assisted-engineering--auditing) · [Citation](#citation)

</div>

---

> [!NOTE]
> **Pre-release staging (`v1.0.0rc1`):** This repository accompanies the forthcoming `bioRxiv v1` preprint. It ships the standalone Python package, boundary-diagnostics toolkit, a leak-stripped summary registry (`2,340` verified manuscript numbers), `19` figure source-data CSV tables, and `4` SHA-256-pinned summary JSON files from the completed blind THP-1 macrophage evaluation. **No trained `.pt` checkpoints, raw `.h5ad` single-cell matrices, or unreleased final-test files are bundled here.** Author ORCIDs, final affiliations, and the versioned Zenodo DOI will be locked at `v1.0.0` (see [RELEASE_CHECKLIST_FORK_A6.md](RELEASE_CHECKLIST_FORK_A6.md)).

> **Paper:** Helal, M. & Riedel, A. *Calibrated Shrinkage Pooling and Empirical Transfer Boundaries for Zero-Shot CRISPRi Perturbation Prediction* (bioRxiv preprint, 2026).

---

## Overview

`tether-crispri` predicts **pseudobulk `log2` fold changes (`log2FC`)** for CRISPR interference (CRISPRi) knockdowns in an unperturbed destination cell context whenever the target gene has already been knocked down in at least one external source screen.

The paper compiles **15 public CRISPRi source screens** — **12 base screens** (`HCT116`, `HEK293T`, `K562`, `RPE1`, `HepG2`, `Jurkat`, `KOLF`, `H1`, `H1R`, `CD4_Rest`, `CD4_8h`, `CD4_48h`) plus **3 extended screens** (`VIP`, `DLD1`, `TELO`); see [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md) for every cell line, study, DOI, and licence. In `Tether-v2`, the small neural denoiser remains trained on the **12 base screens** while the non-learned shrinkage pool expands to all **15 screens** (and during leave-one-study-out development folds, the evaluated study is held out).

```mermaid
flowchart LR
    S["15 source screens (12 base + 3 extended)"] --> G["5-CPM union gate and Stouffer-z2 shrinkage"]
    D["Unperturbed destination controls"] --> G
    G --> P["CPOOL: primary, no weights"]
    G --> M["Optional MLP: 11-64-64-2 (5,058 params)"]
    P --> T["Tether-v1 (A3) / Tether-v2 (V)"]
    M --> T
    P --> O["Pseudobulk log2FC and diagnostics"]
    T --> O
```

| CLI `--mode` | Paper Name | Role | Source Pool | Trained Weights Required? | Description |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `cpool` | `CPOOL` | **Primary method** | 12 base (or user manifest) | No | Matched `1 / L_B1a` calibrated Stouffer-`z^2` shrinkage pooling (zero learned neural weights) |
| `cpool-open` | `CPOOL` (open) | Open-licence-only variant | Manifest entries with `license_tier="open"` | No | Same as `cpool`, filtering to entries marked `"open"` (annotate `license_tier` explicitly; see [REPRODUCING.md](REPRODUCING.md)) |
| `v1` | `Tether-v1` (`A3`) | Registered learned extension | 12 base | Yes (`Vb_all.pt`, not bundled) | Pointwise bounded residual MLP (`cos` loss, `exclude_own=False`) added to the shrinkage pool |
| `v2` | `Tether-v2` (`V`) | Registered learned extension | 12 base (MLP) + 3 extended (pool = 15) | Yes (`wmse_on_all.pt`, not bundled) | Pointwise bounded residual MLP (`WMSE-pb` loss, `exclude_own=True`) combined with the 15-source shrinkage pool |

*Note on checkpoints:* `Vb_all.pt` and `wmse_on_all.pt` are **not** bundled in `v1.0.0rc1`. Reproduce them locally with `tether fit` (see [REPRODUCING.md](REPRODUCING.md)); a separate academic Zenodo weights archive is planned under `CC BY-NC-SA 4.0` pending upstream licence checks (see [LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt](LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt)).

---

## Scientific Scope

> [!IMPORTANT]
> **Read before interpreting or reusing predictions:**
> - **Covered regime only:** Zero-shot prediction of pseudobulk `log2FC` for CRISPRi knockdowns in an unperturbed destination context where the target gene was knocked down (perturbed) in at least one external source screen.
> - **No unseen-target or unseen-cell-type generality claim:** Targets absent from every source screen are returned as zeros (recorded in `missing_targets`). Every performance claim is scoped to the evaluated context; studies are never pooled into one headline average.
> - **Pseudobulk `log2FC`, not synthetic single-cell counts:** Generating synthetic single-cell counts increased maximum mean discrepancy (MMD) distortion in `H1` human embryonic stem cells (`-4.088` control-to-replicate gap units for predicted-mean count emission vs shifted controls; `-3.120` even at the true perturbation mean; negative = farther from real cells than shifted controls).

### Pre-Registered Protocols (Open Science Framework, OSF)

All four study protocols were registered on OSF Registries and remain embargoed until **31 December 2027**. Contexts **`D`, `E`, and `F`** are the three confidential, unreleased final evaluation cell contexts of the **Arc Institute Virtual Cell Challenge (VCC) 2026** (no `D/E/F` identities, outcomes, or expression profiles exist in this repository).

| Protocol | Model / Evaluated Cohort | OSF Link | Status |
| :--- | :--- | :--- | :--- |
| `PUB-E03-DEF` | `Tether-v1` (`A3`) on unreleased Arc VCC 2026 final contexts `D`, `E`, `F` | [osf.io/fum8c](https://osf.io/fum8c) | Embargoed; pending Arc release |
| `PUB-E03-FB` | `Tether-v1` (`A3`) on Parse Biosciences HCASMC (human coronary artery smooth muscle cells; `n = 971` targets) | [osf.io/ysm5p](https://osf.io/ysm5p) | Completed (embargoed) |
| `PUB-E03-V2` | `Tether-v2` (`V`) on unreleased Arc VCC 2026 final contexts `D`, `E`, `F` | [osf.io/a5gsy](https://osf.io/a5gsy) | Embargoed; pending Arc release |
| `PUB-E03-THP1` | Blind 10x Genomics 3' CRISPRi on stimulated THP-1 macrophages + 3 h lipopolysaccharide (LPS; `n = 563` targets, dual-scorer parity `0.0`) | [osf.io/7nf9v](https://osf.io/7nf9v) | Completed (embargoed) |

---

## Headline Empirical Summary

* **Sign convention:** All percentage gains below are **relative loss reductions** `d_rel = 1 - L_model / L_baseline` in `%` (**`+` = lower error / better than baseline; `-` = worse**).
* **Key shorthand** (full definitions in [Glossary](#glossary)): `B1a` = equal-weight cross-source average; `B0` = zero-change baseline; `PM` = target-blind destination panel mean; `B2w` = weighted nested ridge; `WMSE-pb` = response-weighted pseudobulk mean squared error; `DRF` = split-half dynamic-range fraction (`< 0.20` flags noise-limited screens); `n_eff` = median effective number of weighted genes per target (`1 / sum(w_g^2)`); `m*` = oracle post-hoc amplitude slope (`1.0` = well-calibrated, `< 1` = over-amplified).

| Cohort | Status | Primary `WMSE-pb` vs `B1a` | Plain `MSE` vs `B1a` | Key Boundary / Finding |
| :--- | :--- | :---: | :---: | :--- |
| **Grouped development** (5 studies / 6 cell families: Orion `HCT116` & `HEK293T`, Replogle `K562`, `KOLF`, `H1`, `CD4`) | Development | `CPOOL` `+7.3%`, `A3` `+7.7%`, `V` `+9.2%` `[8.6%, 9.9%]` | Positive (`V` non-inferiority passed) | Negative split-half `DRF` in 4/4 non-`H1` development screens with raw cells (`-0.127` in `KOLF` to `-0.211` in `HCT116`; `CD4` excluded because only published `DESeq2` `log2FC`s exist); predicted-to-measured passive paired-state contrast ratios `0.0007–0.0036` |
| **Parse HCASMC** (`PUB-E03-FB`, `n = 971` targets) | Confirmatory (`A3`) / Exploratory (`CPOOL`, `V`) | `A3` `+12.8%` `[10.8%, 15.2%]` (conf.); `CPOOL` `+13.1%`, `V` `+13.9%` (expl.) | `A3` `+34.9%` (expl.) | `A3` vs `CPOOL` `-0.41%` (expl.); oracle `m* = 0.43` (`A3`, expl.); `DRF = -0.254` (expl.) |
| **Blind 10x THP-1 + LPS** (`PUB-E03-THP1`, `n = 563` targets, median `n_eff = 2,799.1` genes) | Confirmatory (3 separate families, never combined) | Pooling `P` (`CPOOL`) `+3.47%` *(beat `B1a` & `B0`; inconclusive vs `PM`)*; `A3` `+3.33%` *(same)*; `V` `+4.27%` *(beat `B1a`, `B0` & `PM`)* | `CPOOL` `+12.08%`, `A3` `+11.36%`, `V` `+12.71%` (expl.) | Only `V` beat `PM` (`+0.99%`) & `A3` (`+0.98%`, zero margin); **`T2-V` (`V` vs `B2w`) `-3.81%` Refuted on `WMSE-pb` vs `+18.88%` plain MSE (expl.) — metric disagreement, no uniform gain**; split-conformal coverage `28.8%` (MSE) to `74.6%` (`WMSE-pb`, expl., below `5/6 = 83.3%` finite-sample ceiling for `k = 5` calibration studies vs nominal `90%`); differentially expressed (DE) gene sign accuracy `< 50%` (`V` `34.8%`, expl.) |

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

After installation, every command below runs on **CPU** in seconds with **zero external data downloads**:

```bash
# Run the full standalone unit, guard, and diagnostics test suite
pytest -q tests

# Run the self-contained synthetic benchmark & diagnostics demo (< 10 s on CPU)
python3 examples/run_toy_benchmark.py

# Reproduce the blind PUB-E03-THP1 3-panel publication figure (verifies SHA-256 hashes first)
# Writes figures/out/figure_thp1.{svg,pdf,png}
python3 figures/plot_thp1_figure.py

# Run the automated confidentiality, leak, path, and registry-invariant audit
python3 scripts/audit_public_release.py
```

---

## CLI Usage

Download the public Perturb-seq screens from [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md) and align them onto the canonical `18,533`-gene HGNC (HUGO Gene Nomenclature Committee) axis. Exact manifest JSON and `.npz` archive key schemas are documented in [REPRODUCING.md](REPRODUCING.md).

```bash
# Primary method: calibrated shrinkage pooling (no trained checkpoint needed)
tether predict \
  --mode cpool \
  --sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --controls dest_controls.npz \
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
  --controls dest_controls.npz \
  --targets target_list.txt \
  --out preds_cpool_open.npz

# Pre-registered Tether-v1 (12-source MLP residual + 12-source shrinkage pool)
tether predict \
  --mode v1 \
  --sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --checkpoint Vb_all.pt \
  --controls dest_controls.npz \
  --targets target_list.txt \
  --out preds_v1.npz

# Pre-registered Tether-v2 (dual pool: 12-source base MLP + 15-source shrinkage pool)
tether predict \
  --mode v2 \
  --sources manifest_15_sources.json \
  --corrector-sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --checkpoint wmse_on_all.pt \
  --controls dest_controls.npz \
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
│   ├── pool.py                 # Counts/delta/GWPS loaders, 5-CPM union gate, Stouffer-z^2 shrinkage, CPOOL
│   ├── corrector.py            # 11 -> 64 -> 64 -> 2 (5,058-param) bounded MLP denoiser & checkpoint I/O
│   ├── calibrate.py            # Matched 1/L_B1a nested/global calibration, holdout line rules, pilot m*
│   ├── predict.py              # End-to-end CPOOL / cpool-open / Tether-v1 / Tether-v2 prediction & toy bench
│   ├── score.py                # WMSE-pb, plain MSE, NMAE, Direction REACH@90%, split-half DRF
│   ├── diagnostics.py          # Paired target bootstrap (95% & Bonferroni), metric disagreement, m*, conformal cap, DE sign acc
│   └── cli.py                  # CLI: `predict`, `fit`, `calibrate-pilot`, `score`, `smoke-test`
├── tests/                      # Standalone synthetic, guard, and diagnostics unit tests
├── examples/
│   └── run_toy_benchmark.py    # Fast CPU demo exercising B1a, CPOOL, Tether-v1, scoring, and diagnostics
├── figures/
│   └── plot_thp1_figure.py     # SHA-256-verified standalone generator for the 3-panel PUB-E03-THP1 figure
├── data/
│   ├── public_numbers.yaml     # 2,340 verified manuscript numbers (15 per-letter D/E/F basal/forecast entries stripped)
│   ├── figure_source_data/     # 19 public figure source-data CSV tables
│   └── thp1_step6_results/     # 4 SHA-256-pinned public PUB-E03-THP1 summary JSONs (zero raw counts)
├── scripts/
│   └── audit_public_release.py # Automated zero-leak, zero-credential, and path-hygiene gate
├── .github/workflows/ci.yml    # GitHub Actions CI (Python 3.11 & 3.12)
├── environment.yml             # Standalone Conda/Mamba environment specification
├── pyproject.toml              # Package metadata and `tether` CLI entry point
├── CITATION.cff / .zenodo.json # Draft citation and Zenodo metadata (ORCIDs & DOI locked at v1.0.0)
├── LICENSE                     # MIT License (Python code, tests, and scripts)
├── LICENSE-DATA-CC-BY-4.0.txt  # CC BY 4.0 licence for original summary data in `data/`
└── LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt  # CC BY-NC-SA 4.0 licence for planned future weights deposit
```

### Documentation Map

| File | Contents |
| :--- | :--- |
| [REPRODUCING.md](REPRODUCING.md) | Step-by-step reproduction guide, input manifest / `.npz` schemas, and all 5 CLI subcommands |
| [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md) | All 15 public source screens & blind cohorts with paper DOIs, accessions, cell types, and upstream licences |
| [PARITY_AND_LIMITATIONS.md](PARITY_AND_LIMITATIONS.md) | Audited numerical parity vs frozen publication runs and explicit unchecked boundaries |
| [DOME_CHECKLIST.md](DOME_CHECKLIST.md) | Walsh et al. (2021) 21-item DOME (Data, Optimization, Model, Evaluation) ML checklist + `THP-1` addendum |
| [RELEASE_CHECKLIST_FORK_A6.md](RELEASE_CHECKLIST_FORK_A6.md) | Remaining pre-release sign-off items before tagging `v1.0.0` (removed/archived at public release) |

---

## Parity & Excluded Assets

- **Verified non-D/E/F numerical parity:** All `3` raw source-format loaders (`counts`, `delta`, and `GWPS` Genome-Wide Perturb-seq `.h5ad`) verified across all `15` public screens, the `11,961`-gene union `5`-CPM (counts per million) gate, `B1a`, and `CPOOL` reproduce the frozen publication pipeline bit-for-bit (`0.0`). `A3` (`4.77e-7`) and `V` (`7.15e-7`) match on `PUB-E03-FB` within float32 rounding, and a single-run GPU API refit of `wmse_on_all` (`V`) with an explicit HGNC alias map reproduced all `5,058` parameters bit-for-bit (`0.0`). See [PARITY_AND_LIMITATIONS.md](PARITY_AND_LIMITATIONS.md) for full details and unchecked boundaries (CPU refit, repeat-run determinism, 12-source CLI refit, and unshipped HGNC alias builder).
- **Explicitly excluded from this repository:** Unreleased Arc VCC 2026 final test data (`D`, `E`, `F`), frozen `.npz` prediction archives containing `D/E/F` control profiles, archived Virtual Cell Challenge submission files (`.vcc`, including historical competition entry #95), pre-trained `.pt` checkpoints, third-party model weights (`PIE`, `TxPert`), raw third-party Perturb-seq `.h5ad` files, and excluded exploratory checks.

---

## Glossary

| Term | Meaning |
| :--- | :--- |
| **`H1` / `H1R`** | Human embryonic stem cell line `H1` (Arc VCC 2025 training split `H1` and validation+test split `H1R`, Roohani et al., 2025). |
| **`FB`** | Short code for the first independent blind cohort: Parse Biosciences HCASMC (`PUB-E03-FB`, `n = 971` targets). |
| **`A/B/C` & `D/E/F`** | Arc Institute VCC 2026 validation control contexts (`A/B/C`, used to build the `11,961`-gene union `5`-CPM gate) and unreleased confidential final test contexts (`D/E/F`). |
| **`CPOOL` / `A3` / `V` / `P`** | `CPOOL` = calibrated shrinkage pooling (`P` = its confirmatory family on `THP-1`); `A3` = `Tether-v1` (12-source cosine-loss MLP + pool); `V` = `Tether-v2` (12-source `WMSE-pb` MLP + 15-source pool). |
| **`B0` / `PM` / `B1a` / `B2w`** | Baselines: `B0` = zero-change prediction; `PM` = target-blind destination panel mean (average response across targets); `B1a` = equal-weight average across source screens; `B2w` = weighted nested ridge regression. (`B1b`/`B1c` weight sources by precision and basal similarity.) |
| **`T1` / `T2-V` / `T3-V`** | Pre-registered `PUB-E03-THP1` confirmatory tests: `T1` = model vs `B1a` (`2%` margin); `T2-V` = `V` vs `B2w` (`2%` margin); `T3-V` = `V` vs `A3` (`0%` margin). |
| **`d_rel` & `pp`** | Relative loss reduction `1 - L_model / L_baseline` (`+` = lower error / better); `pp` = percentage points. |
| **`WMSE-pb` & `MSE`** | `WMSE-pb` = weighted pseudobulk mean squared error where each gene is weighted by its squared, min-max-normalized leave-one-out robust `\|z\|`-score (emphasizing strongly shifted genes); `MSE` = equal-weight mean squared error. |
| **`L_B1a`** | Mean `WMSE-pb` loss of baseline `B1a` on a study family, used for inverse-baseline (`1 / L_B1a`) calibration weighting. |
| **`NMAE` & `Reach@90%`** | `NMAE` = normalized mean absolute error (`mean(\|pred - y\|) / mean(\|y\|)`); `Reach@90%` = sign agreement on the top 10% largest-magnitude true genes (`\|y\| >= q_90(\|y\|)`). |
| **`DRF`** | Split-half **dynamic-range fraction**: `1 - L(half_B, half_A) / L(PM_B, half_A)` across random split-half cell subsets; `DRF < 0.20` (especially `< 0`) marks noise-limited screens. |
| **`n_eff` & `m*`** | `n_eff` = effective number of weighted genes per target (`1 / sum(w_g^2)`); `m*` = oracle post-hoc regression slope of true on predicted `log2FC` (`1.0` = well-calibrated; `< 1` = over-amplified). |
| **Passive paired-state ratio** | Median ratio of predicted to measured perturbation-shift difference when swapping only unperturbed destination controls between two paired cell states (e.g., stimulated vs vehicle or differentiation states; see manuscript). |

---

## AI-Assisted Engineering & Auditing

In keeping with `bioRxiv` and *PLOS Computational Biology* transparency policies, generative AI tools assisted with software engineering, unit tests, documentation polishing, figure-plotting scripts, metadata/DOI checks, and independent code/release auditing:

- **Anthropic Claude (`Opus`)** — independent read-only cross-family adversarial reviews of the staged repository, documentation, and leak gates.
- **OpenAI Codex (`gpt-6.3-astra`)** — standalone diagnostics module (`diagnostics.py`), unit tests, and synthetic CPU demo.
- **Google Gemini / Antigravity (`Neon`)** — packaging, documentation, CI workflow, standalone `THP-1` plotting script, and leak-audit tooling.

**No AI tool is an author or GitHub contributor.** All code, numerical parity checks, scientific claims, and release decisions are verified and owned solely by the human authors (Moutaz Helal and Angela Riedel).

---

## Citation

Machine-readable draft citation metadata is provided in [CITATION.cff](CITATION.cff) (ORCIDs, preprint DOI, and Zenodo DOI will be added upon `v1.0.0` release):

```bibtex
@article{helal2026tether,
  title   = {Calibrated Shrinkage Pooling and Empirical Transfer Boundaries for Zero-Shot CRISPRi Perturbation Prediction},
  author  = {Helal, Moutaz and Riedel, Angela},
  year    = {2026},
  journal = {bioRxiv},
  note    = {Preprint and versioned Zenodo software DOI pending release; code at https://github.com/moutazhelal/tether-crispri}
}
```

## Licences

- **Python code, tests, and scripts:** [MIT License](LICENSE) (Copyright © 2026 Moutaz Helal and Angela Riedel; institutional copyright-holder wording to be confirmed with Angela Riedel / University Hospital Würzburg before `v1.0.0`).
- **Original summary data & figure source CSVs (`data/`):** [CC BY 4.0](LICENSE-DATA-CC-BY-4.0.txt) (also the target licence for the preprint; copyright-holder wording subject to the same pre-`v1.0.0` check).
- **Planned future pre-trained checkpoints & `X-Atlas/Orion` derived tables (not bundled here):** [CC BY-NC-SA 4.0](LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt), archived separately on Zenodo once upstream licence checks complete.
- **Upstream third-party datasets:** Not redistributed here; see [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md).
