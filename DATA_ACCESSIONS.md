# Public Data Accessions & Upstream Licence Boundaries

No raw single-cell expression matrices (`.h5ad`) or third-party model weights are redistributed in this repository. Every public Perturb-seq screen analyzed in the paper can be obtained directly from its original repository below.

---

## 1. Source Training & Development Screens (`12` Base + `3` Extended = `15` Total)

`CPOOL` and `Tether-v1` use the **12 core screens**. `Tether-v2` keeps its MLP trained on the 12 core screens and expands its non-learned shrinkage pool with the **3 additional screens** (`VIP`, `DLD1`, `TELO`).

| Role | Source ID | Study & Cell Context | Paper DOI / URL | Assay / Modality | Public Accession / Data DOI | Upstream Licence / Terms |
|---|---|---|---|---|---|---|
| Core (1/12) | `HCT116` | Xaira Therapeutics (2025), X-Atlas/Orion — HCT116 colon carcinoma | `10.1101/2025.06.11.659105` | 10x 5' v3 FiCS CRISPRi | Hugging Face `Xaira-Therapeutics/X-Atlas-Orion` (rev. `53a5bc98`); Figshare+ `10.25452/figshare.plus.29190726` | `CC BY-NC-SA 4.0` (non-commercial; ShareAlike applies to derived redistributed tables) |
| Core (2/12) | `HEK293T` | Xaira Therapeutics (2025), X-Atlas/Orion — HEK293T embryonic kidney | Same as `HCT116` | 10x 5' v3 FiCS CRISPRi | Same as `HCT116` | `CC BY-NC-SA 4.0` |
| Core (3/12) | `K562` | Replogle et al. (2022), GWPS — K562 leukemia (pseudobulk) | `10.1016/j.cell.2022.05.013` | 10x 3' v3 CRISPRi | Figshare+ `10.25452/figshare.plus.20029387.v1` | `CC BY 4.0` |
| Core (4/12) | `RPE1` | Replogle et al. (2022), essential — RPE1 retinal epithelial (pseudobulk) | Same as `K562` | 10x 3' v3 CRISPRi | Figshare+ `10.25452/figshare.plus.20029387.v1` | `CC BY 4.0` |
| Core (5/12) | `HepG2` | Nadig et al. (2025), essential — HepG2 hepatocellular carcinoma | `10.1038/s41588-025-02169-3` | 10x 3' CRISPRi | GEO `GSE264667` | No licence stated on GEO deposit; usable with citation (not redistributed here) |
| Core (6/12) | `Jurkat` | Nadig et al. (2025), essential — Jurkat T-cell leukemia | Same as `HepG2` | 10x 3' CRISPRi | GEO `GSE264667` | Same as `HepG2` |
| Core (7/12) | `KOLF2.1J` | Nourreddine et al. (2026) — KOLF2.1J human iPSC | `10.1038/s41587-026-03199-w` | CRISPRi Perturb-seq | Figshare+ `10.25452/figshare.plus.27261219.v1` (restricted raw SRA never used) | `CC BY 4.0` on public Figshare+ deposit (secondary CM4AI RO-Crate metadata record states `CC BY-NC-SA 4.0`; not redistributed here) |
| Core (8/12) | `H1` | Arc Institute / Roohani et al. (2025), VCC 2025 — H1 hESC (Train split) | `10.1016/j.cell.2025.06.008` | ProPer-seq CRISPRi | `gs://arc-institute-virtual-cell-atlas/virtual-cell-challenge/2025/` | Arc Virtual Cell Challenge 2025 terms (obtain directly from Arc) |
| Core (9/12) | `H1R` | Arc Institute / Roohani et al. (2025), VCC 2025 — H1 hESC (Val+Test split) | Same as `H1` | ProPer-seq CRISPRi | Same as `H1` | Same as `H1` |
| Core (10/12) | `CD4+ resting` | Zhu et al. (2026) — Primary human CD4+ T cells (resting) | `10.1016/j.cell.2026.08.002` | CRISPRi Perturb-seq (published `DESeq2` `log2FC`) | GEO `GSE314342`; `s3://genome-scale-tcell-perturb-seq/marson2025_data/` | `MIT` (+ CZI Virtual Cells Platform acceptable use) |
| Core (11/12) | `CD4+ 8 h` | Zhu et al. (2026) — Primary human CD4+ T cells (8 h stimulated) | Same as `CD4_Rest` | CRISPRi Perturb-seq (published `DESeq2` `log2FC`) | Same as `CD4_Rest` | Same as `CD4_Rest` |
| Core (12/12) | `CD4+ 48 h` | Zhu et al. (2026) — Primary human CD4+ T cells (48 h stimulated) | Same as `CD4_Rest` | CRISPRi Perturb-seq (published `DESeq2` `log2FC`) | Same as `CD4_Rest` | Same as `CD4_Rest` |
| Additional (13/15) | `VIP` | Bradu et al. / Satija lab (2026) — VIPerturb-seq K562 | `10.64898/2026.02.12.705613` | VIPerturb-seq CRISPRi | Zenodo `10.5281/zenodo.18460279` (v1) | `CC BY 4.0` |
| Additional (14/15) | `DLD1` | Yeung et al. (2026) — DLD-1 colorectal carcinoma (low-MOI) | GEO `GSE337988` | Perturb-seq CRISPRi | GEO `GSE337988` | GEO record unstated; authors' analysis repo (`Genentech/perturbmatch_analysis`) uses `CC BY 4.0` / `MIT` |
| Additional (15/15) | `TELO` | IGVF Consortium / Engreitz lab (2026) — teloHAEC resting (replicates r1+r2) | `data.igvf.org/analysis-sets/IGVFDS2068OODO/` | CC-Perturb-seq CRISPRi | IGVF `IGVFDS2068OODO` (`10.65695/IGVFDS2068OODO`) & `IGVFDS6017INUS` (`10.65695/IGVFDS6017INUS`) | IGVF External Resource Sharing Policy (unrestricted; citation requested) |

---

## 2. Independent Blind Test Cohorts

| Cohort (OSF Protocol ID) | Cohort & Context | Assay / Modality | Public Accession | OSF Pre-Registration | Upstream Terms |
|---|---|---|---|---|---|
| **HCASMC** | IGVF / Quertermous lab — HCASMC-hTERT (`sample_B2` replicate/library, `n = 971` targets) | Parse Biosciences split-pool CRISPRi | IGVF `IGVFDS6248NDUW` (matrices `IGVFFI5999NXAF`, `IGVFFI9007DBZO`; guides `IGVFFI0488LTQU`) | `https://osf.io/ysm5p` (public at bioRxiv v1 release) | IGVF Data Sharing Policy Case 1 (unrestricted public release; `controlled_access = false`) |
| **THP-1** | Yao et al. (2024) — PMA-differentiated THP-1 macrophages + 3 h LPS (`n = 563` evaluated targets) | 10x Genomics 3' conventional CRISPRi | GEO `GSE221321` / sample `GSM6858449` (`GSM6858449_KD_conventional.h5ad.gz`) | `https://osf.io/7nf9v` (public at bioRxiv v1 release) | Public GEO deposit; cite Yao et al. (2024) *Nat. Biotechnol.* `10.1038/s41587-023-01964-9` |
| **Pending Arc D/E/F** | Arc Institute VCC 2026 final test contexts `D`, `E`, `F` (`3 × 300` targets; outcomes **unreleased/pending**) | Confidential until Arc release | Official Arc `vcc` CLI / Virtual Cell Atlas bucket (when released) | `https://osf.io/fum8c` & `https://osf.io/a5gsy` (public at bioRxiv v1 release) | Arc VCC 2026 Official Rules & Terms of Use (zero `D/E/F` profiles or identities deposited here) |

---

## 3. Auxiliary Reference & External Comparator Sources (Not Redistributed)

- **Canonical `18,533`-gene axis & union `5`-CPM gate (`11,961` genes):** Genes with mean control `CPM >= 5` in at least one of the three Arc Institute VCC 2026 validation contexts (`A`, `B`, `C`; `panel_id: vcc2026-val-1`, Arc Challenge Terms).
- **HGNC symbol alias map:** Derived from public CC0 `hgnc_complete_set.txt` (HUGO Gene Nomenclature Committee, `https://www.genenames.org/download/statistics-and-files/`).
- **External published comparators:**
  - `PIE` — Verma et al. (2026), DOI `10.64898/2026.10.02.756297` (Hugging Face `arcinstitute/PIE_replogle_xdataset`; code `github.com/ArcInstitute/pie`).
  - `TxPert` — Wenkel et al. (2026), DOI `10.1038/s41587-026-03113-4`.
  - Cross-validated shrinkage baselines (`Tan CV`) — Tan et al. (2026), `arXiv:2612.06889`.
  - All external comparators remain governed by their original upstream licences; download directly from the upstream authors.

---

## 4. Abbreviations Used Above

- **CC-Perturb-seq / FiCS / ProPer-seq / VIPerturb-seq:** Perturb-seq assay protocols used by the respective studies (see linked paper DOIs).
- **CZI:** Chan Zuckerberg Initiative.
- **GEO / SRA:** NCBI Gene Expression Omnibus / Sequence Read Archive.
- **GWPS:** Genome-Wide Perturb-seq (Replogle et al., 2022).
- **HCASMC-hTERT:** Telomerase-immortalized human coronary artery smooth muscle cells.
- **hESC / iPSC:** Human embryonic stem cell / induced pluripotent stem cell.
- **IGVF:** Impact of Genomic Variation on Function Consortium.
- **LPS / PMA:** Lipopolysaccharide / phorbol 12-myristate 13-acetate.
- **MOI:** Multiplicity of infection (guides per cell).
- **teloHAEC:** Telomerase-immortalized human aortic endothelial cells.
- **VCC:** Arc Institute Virtual Cell Challenge.
