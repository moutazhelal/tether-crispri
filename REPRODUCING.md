# Reproducing Results with `tether-crispri`

This guide covers four levels of reproduction, ordered from fastest (CPU, seconds, zero downloads) to full multi-screen training.

---

## 1. Environment Setup

```bash
mamba env create -f environment.yml
conda activate tether-crispri
pip install --no-deps -e ".[dev]"
```

Verify the installation and confidentiality gate:

```bash
pytest -q tests
python3 scripts/audit_public_release.py
```

---

## 2. Fast Reviewer Smoke Benchmark (< 10 Seconds on CPU)

Run the self-contained synthetic CRISPRi cohort demo, which builds synthetic source screens, fits `CPOOL` and a small `Tether-v1` residual denoiser, evaluates `WMSE-pb` and plain `MSE`, runs paired target bootstrap contrasts with `95%` and Bonferroni-adjusted (`97.5%` at the demo's `m = 2`) intervals, checks metric sign agreement, and estimates the oracle amplitude slope `m*` and finite-sample study-exchangeable conformal cap:

```bash
python3 examples/run_toy_benchmark.py
```

---

## 3. Reproducing the Blind `PUB-E03-THP1` 3-Panel Figure (2 Seconds, Offline)

All four SHA-256-verified summary JSON files from the completed blind 10x CRISPRi evaluation on Yao et al. THP-1 + 3 h LPS (`GSE221321` / `GSM6858449`, OSF `https://osf.io/7nf9v`, `n = 563` targets, dual-implementation parity `0.0`) are shipped under `data/thp1_step6_results/`.

```bash
python3 figures/plot_thp1_figure.py
```

This script verifies the exact SHA-256 digest of each JSON file before plotting and writes:
- `figures/out/figure_thp1.pdf` (vector print figure, `178 × 144 mm`, `>= 7 pt`)
- `figures/out/figure_thp1.png` (`300 dpi`)
- `figures/out/figure_thp1.svg` (editable vector SVG)

All `2,340` public-safe manuscript scalars (with `15` per-letter `D/E/F` basal/forecast rows stripped) live in `data/public_numbers.yaml`, and the `19` public figure source-data CSV tables live in `data/figure_source_data/`.

---

## 4. Running `tether` CLI on Real Preprocessed Source Tables

Obtain the public Perturb-seq screens listed in [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md) from their original accessions and preprocess them onto the canonical `18,533`-gene HGNC axis.

### Predicting with `CPOOL`, `Tether-v1` (`A3`), or `Tether-v2` (`V`)

```bash
# Calibrated shrinkage pooling (no trained checkpoint needed)
tether predict \
  --mode cpool \
  --sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --dest-controls dest_controls.npz \
  --targets target_list.txt \
  --out preds_cpool.npz

# Pre-registered Tether-v2 (12-source MLP residual + 15-source shrinkage pool)
tether predict \
  --mode v2 \
  --sources manifest_15_sources.json \
  --gate union_5cpm_gate.npy \
  --checkpoint wmse_on_all.pt \
  --dest-controls dest_controls.npz \
  --targets target_list.txt \
  --out preds_v2.npz
```

### Fitting a Bounded Residual Corrector (`tether fit`)

```bash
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

> **Important parity notes (see [PARITY_AND_LIMITATIONS.md](PARITY_AND_LIMITATIONS.md)):**
> - `tether fit` defaults to `--own-alias None` and emits a `UserWarning` when `--exclude-own` is active without an explicit HGNC symbol-alias map. Supply a CC0 HGNC alias map (`hgnc_complete_set.txt` -> JSON `{"old_symbol": "canonical_symbol"}`) to reproduce the frozen `wmse_on_all` own-gene exclusion recipe.
> - `tether predict` and `tether fit` keep `exact_frozen=True` (warning-only on near-zero gene MADs) by default to preserve exact frozen parity. Pass `--apply-sd-floor` in new studies to enforce an explicit dispersion floor (addressing the disclosed unfloored MAD edge case in `r791`).
