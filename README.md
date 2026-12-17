<div align="center">

# `tether-crispri`

**Calibrated Shrinkage Pooling (`CPOOL`) and Bounded Residual Transfer (`Tether-v1` / `Tether-v2`) for Zero-Shot CRISPRi Perturbation Prediction**

[![CI](https://github.com/moutazhelal/tether-crispri/actions/workflows/ci.yml/badge.svg)](https://github.com/moutazhelal/tether-crispri/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Version](https://img.shields.io/badge/version-1.0.0rc1-blue)
![Status](https://img.shields.io/badge/status-pre--release%20%28bioRxiv%20v1%20pending%29-orange)
![License](https://img.shields.io/badge/license-pending%20confirmation-lightgrey)

[Overview](#overview) · [Scientific Scope](#scientific-scope) · [Headline Results](#headline-empirical-summary) · [Quickstart](#quickstart) · [CLI Usage](#cli-usage) · [Repository Layout](#repository-layout) · [Parity & Limits](#parity--excluded-assets) · [Citation](#citation)

</div>

---

> [!NOTE]
> **Pre-release staging (`v1.0.0rc1`):** This repository accompanies the forthcoming `bioRxiv v1` preprint and contains the standalone Python package, boundary-diagnostics toolkit, leak-stripped registry (`2,340` verified entries), `19` public figure source-data CSVs, and `4` SHA-256-pinned `PUB-E03-THP1` summary JSONs. **No trained `.pt` checkpoints, raw `.h5ad` matrices, or unreleased `D/E/F` files are bundled here.** Final licence texts, ORCIDs, and the versioned Zenodo DOI will be locked at `v1.0.0` (see [RELEASE_CHECKLIST_FORK_A6.md](RELEASE_CHECKLIST_FORK_A6.md)).

> **Paper:** Helal, M. & Riedel, A. *Calibrated Shrinkage Pooling and Empirical Transfer Boundaries for Zero-Shot CRISPRi Perturbation Prediction* (bioRxiv preprint, 2026).

---

## Overview

`tether-crispri` predicts pseudobulk `log2` fold changes for CRISPRi knockdowns in an unperturbed destination context when the target gene has been knocked down in at least one external source screen.

```mermaid
flowchart LR
    S["External source screens (up to 15)"] --> G["5-CPM union gate and Stouffer-z2 shrinkage"]
    D["Unperturbed destination controls"] --> G
    G --> P["CPOOL: primary, no weights"]
    G --> M["Optional MLP: 11-64-64-2 (5,058 params)"]
    P --> T["Tether-v1 (A3) / Tether-v2 (V)"]
    M --> T
    P --> O["Pseudobulk log2FC and diagnostics"]
    T --> O
```

| Mode | Paper Name | Role | Trained Weights Required? | Description |
| :--- | :--- | :--- | :---: | :--- |
| `cpool` | `CPOOL` | **Primary method** | No | Matched `1 / L_B1a` calibrated Stouffer-`z^2` shrinkage pooling across source screens |
| `v1` | `Tether-v1` (`A3`) | Registered learned extension | Yes (`Vb_all.pt`, not bundled) | Pointwise bounded residual MLP (`cos` loss) added to the shrinkage pool |
| `v2` | `Tether-v2` (`V`) | Registered learned extension | Yes (`wmse_on_all.pt`, not bundled) | Pointwise bounded residual MLP (`WMSE-pb` loss, own-gene excluded) with 15-source pool |

*Note: `Vb_all.pt` and `wmse_on_all.pt` are not bundled in `v1.0.0rc1`. Reproduce checkpoints locally with `tether fit` (see [REPRODUCING.md](REPRODUCING.md)); a separate weights archive is pending licence review under [LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt](LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt).*

---

## Scientific Scope

> [!IMPORTANT]
> **Read before interpreting or reusing predictions:**
> - **Covered regime only:** Zero-shot prediction of pseudobulk `log2` fold changes for CRISPRi knockdowns in an unperturbed destination context where the target gene was knocked down in at least one external source screen.
> - **No unseen-target or unseen-cell-type generality claim:** Targets absent from every source screen are returned as zeros (recorded in `missing_targets`). All performance claims are scoped to the evaluated context; studies are never pooled.
> - **Pseudobulk `log2FC`, not synthetic single-cell counts:** Generating synthetic single-cell counts distorts gene-level marginals even at the true perturbation mean (`-4.088` `H1` replicate-gap units in development).

### Pre-Registered Protocols (OSF Registries)

All four study protocols are currently embargoed until **31 December 2027**:

| Protocol | Model / Scope | OSF Link | Status |
| :--- | :--- | :--- | :--- |
| `PUB-E03-DEF` | `Tether-v1` (`A3`) on pending final contexts `D`, `E`, `F` | [osf.io/fum8c](https://osf.io/fum8c) | Embargoed; pending Arc release |
| `PUB-E03-FB` | `Tether-v1` (`A3`) on Parse HCASMC (`n = 971` targets) | [osf.io/ysm5p](https://osf.io/ysm5p) | Completed (embargoed) |
| `PUB-E03-V2` | `Tether-v2` (`V`) on pending final contexts `D`, `E`, `F` | [osf.io/a5gsy](https://osf.io/a5gsy) | Embargoed; pending Arc release |
| `PUB-E03-THP1` | Blind 10x CRISPRi on stimulated THP-1 macrophages (`n = 563`, dual parity `0.0`) | [osf.io/7nf9v](https://osf.io/7nf9v) | Completed (embargoed) |

---

## Headline Empirical Summary

Strictly scoped by context and pre-registration status:

| Cohort | Status | Primary `WMSE-pb` vs `B1a` | Plain `MSE` vs `B1a` | Key Boundary / Finding |
| :--- | :--- | :---: | :---: | :--- |
| **Grouped development** (5 studies / 6 families) | Development | `CPOOL` `+7.3%`, `A3` `+7.7%`, `V` `+9.2%` `[8.6%, 9.9%]` | Positive (`V` non-inferiority passed) | Negative split-half `DRF` in 4/4 non-`H1` development screens (`-0.127` to `-0.211`); passive paired-state ratios `0.0007–0.0036` |
| **Parse HCASMC** (`PUB-E03-FB`, `n = 971`) | Confirmatory (`A3`) / Exploratory (`CPOOL`, `V`) | `A3` `+12.8%` `[10.8%, 15.2%]` (conf.); `CPOOL` `+13.1%`, `V` `+13.9%` (expl.) | `A3` `+34.9%` (expl.) | `A3` vs `CPOOL` `-0.41%` (expl.); oracle `m* = 0.43` (`A3`, expl.); `DRF = -0.254` (expl.) |
| **Blind 10x THP-1 + LPS** (`PUB-E03-THP1`, `n = 563`, `n_eff = 2,799.1`) | Confirmatory (3 separate families, never combined) | `P` (`CPOOL`) `+3.47%` (Row 2); `A3` `+3.33%` (Row 2); `V` `+4.27%` (Row 1) | `CPOOL` `+12.08%`, `A3` `+11.36%`, `V` `+12.71%` (expl.) | Only `V` beat panel mean (`+0.99%`) & `A3` (`+0.98%`); **`T2-V` (`V` vs `B2w`) `-3.81%` Refuted on `WMSE-pb` vs `+18.88%` plain MSE (expl.) — metric disagreement, no uniform gain**; conformal `28.8%` (MSE) to `74.6%` (`WMSE-pb`, expl., below `83.3%` cap); DE sign acc. `< 50%` (`V` `34.8%`, expl.) |

---

## Quickstart

After installation, all verification commands in Step 2 run on **CPU** in seconds with **zero external data downloads**.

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

### 2. Verify Tests, Demo, Figure, and Release Audit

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

Preprocess the public Perturb-seq screens listed in [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md) onto the canonical `18,533`-gene HGNC axis, then run `tether`:

```bash
# Primary method: calibrated shrinkage pooling (no trained checkpoint needed)
tether predict \
  --mode cpool \
  --sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --dest-controls dest_controls.npz \
  --targets target_list.txt \
  --out preds_cpool.npz
```

<details>
<summary>Show <code>Tether-v2</code> prediction and <code>tether fit</code> training commands</summary>

```bash
# Pre-registered Tether-v2 (12-source MLP residual + 15-source shrinkage pool)
tether predict \
  --mode v2 \
  --sources manifest_15_sources.json \
  --gate union_5cpm_gate.npy \
  --checkpoint wmse_on_all.pt \
  --dest-controls dest_controls.npz \
  --targets target_list.txt \
  --out preds_v2.npz

# Fit a bounded residual corrector (supply a CC0 HGNC alias JSON to match frozen own-gene exclusion)
tether fit \
  --sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --loss wmse \
  --exclude-own \
  --own-alias hgnc_own_gene_map.json \
  --device cuda \
  --seed 0 \
  --out wmse_on_all.pt
```

See [REPRODUCING.md](REPRODUCING.md) for key flags, `--apply-sd-floor`, and step-by-step details.

</details>

---

## Repository Layout

```text
tether-crispri/
├── src/tether/
│   ├── pool.py                 # Counts/GWPS loaders, 5-CPM union gate, Stouffer-z^2 shrinkage, CPOOL
│   ├── corrector.py            # 11 -> 64 -> 64 -> 2 (5,058-param) bounded MLP denoiser & checkpoint I/O
│   ├── calibrate.py            # Matched 1/L_B1a nested/global calibration, holdout line rules, pilot m*
│   ├── predict.py              # End-to-end CPOOL / Tether-v1 (A3) / Tether-v2 (V) prediction & synthetic bench
│   ├── score.py                # WMSE-pb, plain MSE, NMAE, Reach@90%, split-half DRF
│   ├── diagnostics.py          # Paired target bootstrap (95% & Bonferroni), metric disagreement, m*, conformal cap, DE sign acc
│   └── cli.py                  # `tether predict` and `tether fit` CLI
├── tests/                      # Standalone synthetic, guard, and diagnostics unit tests
├── examples/
│   └── run_toy_benchmark.py    # Fast CPU reviewer demo exercising CPOOL, Tether-v1, scoring, and diagnostics
├── figures/
│   └── plot_thp1_figure.py     # SHA-256-verified standalone generator for the 3-panel PUB-E03-THP1 figure
├── data/
│   ├── public_numbers.yaml     # 2,340 verified manuscript numbers (15 per-letter D/E/F basal/forecast rows stripped)
│   ├── figure_source_data/     # 19 public figure source-data CSV tables
│   └── thp1_step6_results/     # 4 SHA-256-pinned public PUB-E03-THP1 summary JSONs (zero raw counts)
├── scripts/
│   └── audit_public_release.py # Automated zero-leak, zero-credential, and path-hygiene gate
├── .github/workflows/ci.yml    # GitHub Actions CI (Python 3.11 & 3.12)
├── environment.yml             # Standalone Conda/Mamba environment specification
├── pyproject.toml              # Package metadata and CLI entry point
├── CITATION.cff / .zenodo.json # Citation and Zenodo archive metadata (draft pending author release sign-off)
└── LICENSE*                    # Proposed code/data/weight licence placeholders (pending Fork A6 / PUB-D031 sign-off)
```

### Documentation Map

| File | Contents |
| :--- | :--- |
| [REPRODUCING.md](REPRODUCING.md) | Four-level reproduction guide (tests, toy demo, `PUB-E03-THP1` figure, real CLI runs) |
| [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md) | All public Perturb-seq accessions, DOIs, and upstream licence boundaries |
| [PARITY_AND_LIMITATIONS.md](PARITY_AND_LIMITATIONS.md) | Audited numerical parity vs frozen publication runs and explicit unchecked boundaries |
| [DOME_CHECKLIST.md](DOME_CHECKLIST.md) | Walsh et al. (2021) 21-item DOME ML validation checklist + `THP-1` addendum |
| [RELEASE_CHECKLIST_FORK_A6.md](RELEASE_CHECKLIST_FORK_A6.md) | Pre-publication sign-off checklist (`Fork A6` / `PUB-D031`) |

---

## Parity & Excluded Assets

- **Verified non-D/E/F numerical parity:** All `15` raw public source loaders, the `11,961`-gene union `5`-CPM gate, `B1a`, and `CPOOL` reproduce the frozen publication pipeline bit-for-bit (`0.0`); `A3` (`4.77e-7`) and `V` (`7.15e-7`) match on `PUB-E03-FB` within float32 rounding, and a single-run GPU API refit of `wmse_on_all` (`V`) with an explicit HGNC alias map reproduced all `5,058` parameters bit-for-bit (`0.0`). See [PARITY_AND_LIMITATIONS.md](PARITY_AND_LIMITATIONS.md) for full details and unchecked boundaries (CPU refit, repeat-run determinism, 12-source CLI refit, and unshipped HGNC alias builder).
- **Explicitly excluded from this repository:** Unreleased Arc final test data (`D`, `E`, `F`), frozen `.npz` prediction archives containing `D/E/F` control profiles, historical competition `Entry 95` `.vcc` archives, third-party model weights (`PIE`, `TxPert`), raw third-party Perturb-seq `.h5ad` files, and excluded exploratory checks.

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

## Licences & Governance Notice (`Fork A6` / `PUB-D031`)

This repository is staged for open release pending final human-author confirmation of code/data/weight licence texts (`LICENSE`, `LICENSE-DATA-CC-BY-4.0.txt`, `LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt`), ORCIDs, and Zenodo DOI minting. See [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md) for upstream dataset terms.
