# Pre-Release Sign-Off Checklist (Private Staging Only)

> **Status (17 December 2026):** Staged privately at `https://github.com/moutazhelal/tether-crispri` (`v1.0.0rc1`). **Repository is private, no `v1.0.0` tag has been created, and no Zenodo DOI has been minted.** Remove or archive this checklist file before flipping the repository public at `v1.0.0`.

## 1. Automated Readiness Checks
- [x] Standalone unit, guard & diagnostics test suite (`pytest -q tests`): **24 passed, 1 expected warning** (non-`D/E/F` parity facts & open boundaries documented in `PARITY_AND_LIMITATIONS.md`).
- [x] Fast CPU synthetic demo (`python3 examples/run_toy_benchmark.py`): runs end-to-end in `< 10 s` on CPU with zero external data downloads.
- [x] Standalone `PUB-E03-THP1` figure regeneration (`python3 figures/plot_thp1_figure.py`): verifies all `4` SHA-256 digests and outputs vector PDF/SVG + 300-dpi PNG.
- [x] Standalone environment spec (`environment.yml` + `pyproject.toml`) and GitHub Actions CI (`.github/workflows/ci.yml`, Python 3.11 & 3.12).
- [x] Confidentiality, leak, path & registry-invariant audit (`python3 scripts/audit_public_release.py --forbidden-names-file /path/outside/repo/sealed_names.txt`, zero self-exemption, zero sealed names or reversible hashes stored in-repo): **`ACTIVE (3 out-of-tree entries checked)` → `PASS`**, `2,340/2,340` public-safe registry invariant OK (`15` per-letter `D/E/F` basal/forecast entries stripped).
- [x] Licences confirmed by author (17 Dec 2026): **`MIT`** (`LICENSE`), **`CC BY 4.0`** (`LICENSE-DATA-CC-BY-4.0.txt` and preprint target), **`CC BY-NC-SA 4.0`** (`LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt`, future separate Zenodo deposit only; no weights bundled).

## 2. Remaining Human-Author Checks Before Flipping Public (`v1.0.0`)
- [ ] **Copyright-holder check (Germany / `§ 69b` & `§ 43 UrhG`):** Confirm with Angela Riedel / University Hospital Würzburg whether `LICENSE` (code) and `LICENSE-DATA-CC-BY-4.0.txt` (data/docs) should list `2026 Moutaz Helal and Angela Riedel` or name the institution.
- [ ] **Upstream terms:** Confirm Arc VCC 2026 Terms of Use compliance and reconcile the KOLF2.1J metadata note (Figshare+ `CC BY 4.0` vs secondary CM4AI RO-Crate `CC BY-NC-SA 4.0`) before publishing any future derived weights archive.
- [ ] **Authorship & metadata (`CITATION.cff`, `.zenodo.json`, `pyproject.toml`):** Add ORCIDs, confirm affiliations for **Moutaz Helal** and **Angela Riedel**, remove `[CONFIRM]` / `DRAFT` / `_status` markers, set `date-released`, and bump `1.0.0rc1` → `1.0.0`.
- [ ] **OSF embargoes (`osf.io/fum8c`, `osf.io/ysm5p`, `osf.io/a5gsy`, `osf.io/7nf9v`):** Keep all four embargoed to `31 December 2027` unless explicitly lifting selected ones (irreversible).
- [ ] **Maintenance pledge:** State intended post-publication maintenance level (e.g., archival bug-fix only vs active maintenance).

## 3. Exact Public Release Flow (On `bioRxiv v1` Upload Day)
1. Complete the checkboxes above, remove this checklist file (along with the two links to it in `README.md`), and re-run `pytest -q tests`, `python3 examples/run_toy_benchmark.py`, `python3 figures/plot_thp1_figure.py`, and `python3 scripts/audit_public_release.py --forbidden-names-file /path/outside/repo/sealed_names.txt`.
2. Push to `https://github.com/moutazhelal/tether-crispri` (confirm green CI), toggle **Private → Public**, connect Zenodo, and publish the **`v1.0.0`** GitHub Release.
3. Copy the minted versioned **Zenodo DOI** and confirmed repository URL/licences into `bioRxiv v1` `Declarations and Availability`, and log final SHA-256s in the private planning workspace's `project/assistance-log.md`.
