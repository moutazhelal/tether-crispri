# Public Data Accessions & Upstream Licence Boundaries

No raw single-cell expression matrices (`.h5ad`) or third-party model weights are redistributed in this repository. Every public Perturb-seq screen analyzed in the paper can be obtained directly from its original repository below.

---

## 1. Source Training & Development Screens (`12` Base + `3` Extended in `Tether-v2`)

| Role | Source ID | Study & Cell Context | Assay / Modality | Public Accession / DOI | Upstream Licence / Terms |
|---|---|---|---|---|---|
| Base (1/12) | `HCT116` | Xaira Therapeutics (2025), X-Atlas/Orion — HCT116 | 10x 5' v3 FiCS CRISPRi | Hugging Face `Xaira-Therapeutics/X-Atlas-Orion` (rev. `53a5bc98`); Figshare+ `10.25452/figshare.plus.29190726` | `CC BY-NC-SA 4.0` (non-commercial; ShareAlike applies to derived redistributed tables) |
| Base (2/12) | `HEK293T` | Xaira Therapeutics (2025), X-Atlas/Orion — HEK293T | 10x 5' v3 FiCS CRISPRi | Same as `HCT116` | `CC BY-NC-SA 4.0` |
| Base (3/12) | `K562` | Replogle et al. (2022), GWPS — K562 bulk | 10x 3' v3 CRISPRi | Figshare+ `10.25452/figshare.plus.20029387.v1` | `CC BY 4.0` |
| Base (4/12) | `RPE1` | Replogle et al. (2022), essential — RPE1 bulk | 10x 3' v3 CRISPRi | Figshare+ `10.25452/figshare.plus.20029387.v1` | `CC BY 4.0` |
| Base (5/12) | `HepG2` | Nadig et al. (2025), essential — HepG2 | 10x 3' CRISPRi | GEO `GSE264667` | No licence stated on GEO deposit; usable with citation (not redistributed here) |
| Base (6/12) | `Jurkat` | Nadig et al. (2025), essential — Jurkat | 10x 3' CRISPRi | GEO `GSE264667` | Same as `HepG2` |
| Base (7/12) | `KOLF` | Nourreddine et al. (2026) — KOLF2.1J human iPSC | CRISPRi Perturb-seq | Figshare+ `10.25452/figshare.plus.27261219.v1` (restricted raw SRA never used) | `CC BY 4.0` on public Figshare+ deposit (secondary RO-Crate conflict noted; not redistributed here) |
| Base (8/12) | `H1` | Arc Institute / Roohani et al. (2025), VCC 2025 — H1 hESC (Train) | ProPer-seq CRISPRi | `gs://arc-institute-virtual-cell-atlas/virtual-cell-challenge/2025/` | Arc Virtual Cell Challenge 2025 terms (obtain directly from Arc) |
| Base (9/12) | `H1R` | Arc Institute / Roohani et al. (2025), VCC 2025 — H1 hESC (Val+Test) | ProPer-seq CRISPRi | Same as `H1` | Same as `H1` |
| Base (10/12) | `CD4_Rest` | Zhu et al. (2025/2026) — Primary human CD4+ T cells (Resting) | CRISPRi Perturb-seq (DESeq2 LFC) | GEO `GSE314342`; `s3://genome-scale-tcell-perturb-seq/marson2025_data/` | `MIT` (+ CZI Virtual Cells Platform acceptable use) |
| Base (11/12) | `CD4_8h` | Zhu et al. (2025/2026) — Primary human CD4+ T cells (8 h stim) | CRISPRi Perturb-seq | Same as `CD4_Rest` | Same as `CD4_Rest` |
| Base (12/12) | `CD4_48h` | Zhu et al. (2025/2026) — Primary human CD4+ T cells (48 h stim) | CRISPRi Perturb-seq | Same as `CD4_Rest` | Same as `CD4_Rest` |
| Ext. (13/15) | `VIP` | Bradu et al. / Satija lab (2026) — VIPerturb-seq K562 | CRISPRi Perturb-seq | Zenodo `10.5281/zenodo.18460279` (v1) | `CC BY 4.0` |
| Ext. (14/15) | `DLD1` | Yeung et al. (2026) — DLD-1 low-MOI Perturb-seq | CRISPRi Perturb-seq | GEO `GSE337988` | GEO record unstated; authors' analysis repo (`Genentech/perturbmatch_analysis`) uses `CC BY 4.0` / `MIT` |
| Ext. (15/15) | `TELO` | IGVF Consortium / Engreitz lab (2026) — teloHAEC resting r1+r2 | CC-Perturb-seq CRISPRi | IGVF `IGVFDS2068OODO` (`10.65695/IGVFDS2068OODO`) & `IGVFDS6017INUS` (`10.65695/IGVFDS6017INUS`) | IGVF External Resource Sharing Policy (unrestricted; citation requested) |

---

## 2. Independent Blind Test Cohorts

| Study | Cohort & Context | Assay / Modality | Public Accession | OSF Pre-Registration | Upstream Terms |
|---|---|---|---|---|---|
| **`PUB-E03-FB`** | IGVF / Quertermous lab — HCASMC-hTERT (`sample_B2`, `n = 971` targets) | Parse split-pool CRISPRi | IGVF `IGVFDS6248NDUW` (matrices `IGVFFI5999NXAF`, `IGVFFI9007DBZO`; guides `IGVFFI0488LTQU`) | `https://osf.io/ysm5p` (embargoed to 31 Dec 2027) | IGVF Policy Case 1 (unrestricted; controlled access `false`) |
| **`PUB-E03-THP1`** | Yao et al. (2024) — Stimulated THP-1 macrophages + 3 h LPS (`n = 563` evaluated targets) | 10x Genomics conventional CRISPRi | GEO `GSE221321` / sample `GSM6858449` (`GSM6858449_KD_conventional.h5ad.gz`) | `https://osf.io/7nf9v` (embargoed to 31 Dec 2027) | Public GEO deposit; cite Yao et al. (2024) *Nat. Biotechnol.* `10.1038/s41587-023-01964-9` |
| **`PUB-E03-DEF` / `PUB-E03-V2`** | Arc Institute Virtual Cell Challenge 2026 final contexts `D`, `E`, `F` (`3 × 300` targets; outcomes **unreleased/pending**) | Confidential until Arc release | Official Arc `vcc` CLI / Virtual Cell Atlas bucket (when released) | `https://osf.io/fum8c` & `https://osf.io/a5gsy` (embargoed to 31 Dec 2027) | Arc Virtual Cell Challenge 2026 Official Rules & Terms of Use (zero `D/E/F` profiles or identities deposited here) |

---

## 3. Auxiliary Reference & External Comparator Sources (Not Redistributed)

- **Canonical `18,533`-gene axis & validation `A/B/C` union `5`-CPM gate (`11,961` genes):** Derived from Arc Institute VCC 2026 validation controls (`panel_id: vcc2026-val-1`, Arc Challenge Terms).
- **HGNC symbol alias map:** Derived from public CC0 `hgnc_complete_set.txt` (HUGO Gene Nomenclature Committee).
- **External published comparators (`PIE`, `TxPert`):** Third-party models governed by their respective upstream non-commercial/open licences (`arcinstitute/PIE_replogle_xdataset`, `github.com/ArcInstitute/pie`, `TxPert`); cite original papers and download directly from upstream authors.
