# Reproducing Results with `tether-crispri`

This guide covers five parts, ordered from fastest offline checks (CPU, seconds, zero external data downloads) to running the `tether` CLI on preprocessed real Perturb-seq screens.

---

## 1. Environment Setup

```bash
git clone https://github.com/moutazhelal/tether-crispri.git
cd tether-crispri

mamba env create -f environment.yml
conda activate tether-crispri
pip install --no-deps -e ".[dev]"
```

Verify the installation and automated confidentiality gate:

```bash
pytest -q tests
python3 scripts/audit_public_release.py
```

---

## 2. Fast Synthetic Smoke Benchmark (< 10 Seconds on CPU)

Run the self-contained synthetic CRISPRi cohort demo, which builds synthetic source screens, fits `CPOOL` (calibrated shrinkage pooling) and a small `Tether-v1` cosine-loss residual denoiser, evaluates `WMSE-pb` (response-weighted pseudobulk MSE) and plain `MSE`, runs paired target bootstrap contrasts with `95%` and Bonferroni-adjusted (`97.5%` at the demo's `m = 2`) intervals, checks metric sign agreement, and estimates the oracle amplitude slope `m*` (`1.0` = well-calibrated; `< 1` = over-amplified) and finite-sample study-exchangeable conformal cap (`k / (k + 1)`):

```bash
python3 examples/run_toy_benchmark.py
```

---

## 3. Reproducing the Blind `PUB-E03-THP1` 3-Panel Figure (~2 Seconds, Offline)

All four SHA-256-verified summary JSON files from the completed blind 10x Genomics CRISPRi evaluation on Yao et al. THP-1 macrophages + 3 h LPS (`GSE221321` / `GSM6858449`, OSF `https://osf.io/7nf9v`, `n = 563` targets, dual-implementation parity `0.0`) are shipped under `data/thp1_step6_results/`. Here "Step 6" denotes the unblinded evaluation phase of the pre-registered protocol (distinct from Step 4 prediction using only input controls).

```bash
python3 figures/plot_thp1_figure.py
```

This script verifies the exact SHA-256 digest of each JSON file before plotting and writes:
- `figures/out/figure_thp1.pdf` (vector print figure, `178 × 144 mm`, `>= 7 pt`)
- `figures/out/figure_thp1.png` (`300 dpi`)
- `figures/out/figure_thp1.svg` (editable vector SVG)

All `2,340` public-safe manuscript scalars (with `15` per-letter `D/E/F` basal-expression and forecast entries stripped) live in `data/public_numbers.yaml`, and the `19` public figure source-data CSV tables live in `data/figure_source_data/`.

---

## 4. Input File Schemas & Preprocessing

`tether predict` and `tether fit` operate on pre-aligned pseudobulk archives rather than raw single-cell `.h5ad` count matrices (except Replogle Genome-Wide Perturb-seq `GWPS` pseudobulk `.h5ad` files). Download the public screens listed in [DATA_ACCESSIONS.md](DATA_ACCESSIONS.md) and align genes onto the canonical `18,533`-gene HGNC axis.

### Source Manifest JSON (`manifest_12_sources.json` / `manifest_15_sources.json`)

Paths may be absolute or relative to the manifest file.

```json
{
  "sources": [
    {
      "name": "K562",
      "study": "Replogle",
      "path": "sources/K562_gwps_pseudobulk.h5ad",
      "format": "gwps",
      "license_tier": "open"
    },
    {
      "name": "HCT116",
      "study": "Orion",
      "path": "sources/HCT116_counts.npz",
      "format": "npz",
      "license_tier": "academic-nc-sa"
    },
    {
      "name": "VIP",
      "study": "Replogle",
      "path": "sources/VIP_counts.npz",
      "format": "npz",
      "license_tier": "open",
      "added": true
    }
  ]
}
```

> **Important `license_tier` warning:** If `"license_tier"` is omitted on an entry, `tether` defaults it to `"open"`. When running `--mode cpool-open` (which keeps only `"open"` entries), **explicitly set** `"license_tier": "academic-nc-sa"` (or another non-`"open"` tag) on every non-commercial or restricted screen so it is not included by mistake.

### Required Archive Keys

| File | Format | Required Keys / Layout |
| :--- | :--- | :--- |
| Source table (`format: "npz"`) | `.npz` | `targets` (1D strings), `n_cells` (or `n`, cell counts per target), and either **precomputed** (`delta` or `y` `[T, G]`, `basal` `[G]`, optional `avail` `[G]` bool) or **pooled raw counts** (`sums` `[T, G]` including a `"non-targeting"` row, optional `avail` `[G]` bool) |
| Source table (`format: "gwps"`) | `.h5ad` | Replogle pseudobulk `.h5ad` with `var["gene_name"]`, `obs["num_cells_filtered"]` (or `num_cells_unfiltered`), and `_`-delimited target symbols in `obs_names` (including a control label) |
| `dest_controls.npz` | `.npz` | `basal` (`[G]` mean control CPM), `genes` (`[G]` canonical gene symbols), optional `avail` (`[G]` bool), optional `gate` (`[G]` bool) |
| `union_5cpm_gate.npy` (or `.npz`) | `.npy` / `.npz` | 1D boolean mask (`[G]`) of genes with mean control `CPM > 5` in at least one reference context (if `.npz`, stored under key `gate`) |
| `genes_18533.txt` / `target_list.txt` | plain text | One canonical gene symbol per line |
| `hgnc_own_gene_map.json` | JSON | Flat `{"old_or_alias_symbol": "canonical_symbol"}` object (or wrapped under key `"map"`), built from public CC0 `hgnc_complete_set.txt` (`prev_symbol` / `alias_symbol` → `symbol`, downloadable from `https://www.genenames.org/download/statistics-and-files/`). The frozen `Tether-v2` alias map had `SHA-256 08df6617…`. |

---

## 5. Running the `tether` CLI on Preprocessed Source Tables

`tether` exposes five subcommands (`tether <cmd> --help` prints all options):
- `predict` — predict destination pseudobulk `log2FC` (`cpool`, `cpool-open`, `v1`, `v2`)
- `fit` — fit the 5,058-parameter bounded residual MLP corrector
- `calibrate-pilot` — closed-form 10–20-target destination pilot amplitude calibration
- `score` — compute `WMSE-pb`, plain `MSE`, `NMAE`, `Direction REACH@90%`, and split-half `DRF`
- `smoke-test` — run a deterministic synthetic CPU end-to-end check

### Predicting (`tether predict`)

```bash
# Primary method: calibrated shrinkage pooling (no trained checkpoint needed)
tether predict \
  --mode cpool \
  --sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --controls dest_controls.npz \
  --targets target_list.txt \
  --out preds_cpool.npz

# Open-licence-only pooling (retains only entries with license_tier="open")
tether predict \
  --mode cpool-open \
  --sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --controls dest_controls.npz \
  --targets target_list.txt \
  --out preds_cpool_open.npz

# Pre-registered Tether-v1 (12-source cosine-loss MLP residual + 12-source pool)
tether predict \
  --mode v1 \
  --sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --checkpoint Vb_all.pt \
  --controls dest_controls.npz \
  --targets target_list.txt \
  --out preds_v1.npz

# Pre-registered Tether-v2 (dual pool: 12-source base MLP + 15-source shrinkage pool)
# You may omit --corrector-sources if the 3 extended entries in manifest_15_sources.json set "added": true.
tether predict \
  --mode v2 \
  --sources manifest_15_sources.json \
  --corrector-sources manifest_12_sources.json \
  --gate union_5cpm_gate.npy \
  --checkpoint wmse_on_all.pt \
  --controls dest_controls.npz \
  --targets target_list.txt \
  --out preds_v2.npz
```

### Fitting a Bounded Residual Corrector (`tether fit`)

```bash
# Tether-v2 recipe (WMSE-pb loss, own-gene excluded)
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

# For Tether-v1 recipe, use --train-loss cos --no-exclude-own --out Vb_all.pt
```

> **Key parity notes (see [PARITY_AND_LIMITATIONS.md](PARITY_AND_LIMITATIONS.md)):**
> - `tether fit` defaults to `--own-alias None` and emits a `UserWarning` when `--exclude-own` is active without an explicit HGNC symbol-alias map. Supply `hgnc_own_gene_map.json` to match the frozen `wmse_on_all` own-gene exclusion recipe.
> - `tether predict` and `tether fit` keep `exact_frozen=True` (warning-only on near-zero gene MADs, `SD < 1e-6`) by default to preserve exact frozen parity. Pass `--apply-sd-floor` in new studies to enforce an explicit dispersion floor (addressing the disclosed unfloored-MAD edge case).
