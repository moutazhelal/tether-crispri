# Pre-Upload Sign-Off Checklist — `Fork A6` / `PUB-D031` (Local Staging Only)

> **Status (16 December 2026):** Staged locally inside `release/tether-crispri-public/`. **ZERO public repository has been created and ZERO Zenodo DOI has been minted.** Nothing is pushed publicly until explicit human-author sign-off.

## 1. Automated Readiness Checks (Already Passing Locally)
- [x] Standalone unit, guard & diagnostics test suite (`PYTHONPATH=src pytest -q tests`): **24 passed, 1 warning** (`7` standalone guards + `11` diagnostics tests + `6` toy-pipeline smoke tests; non-D/E/F parity facts & open boundaries documented in `PARITY_AND_LIMITATIONS.md`).
- [x] Fast CPU reviewer demo (`python3 examples/run_toy_benchmark.py`): runs end-to-end in `< 2 s` on CPU with zero downloads.
- [x] Standalone `PUB-E03-THP1` figure regeneration (`python3 figures/plot_thp1_figure.py`): verifies all `4` SHA-256 digests and outputs vector PDF/SVG + 300-dpi PNG.
- [x] Standalone environment spec (`environment.yml` + `pyproject.toml`) and GitHub Actions CI (`.github/workflows/ci.yml`).
- [x] Pre-upload confidentiality, leak, path & registry-invariant audit (`python3 scripts/audit_public_release.py`, zero self-exemption, zero sealed names or reversible hashes stored in-repo; supports out-of-tree `--forbidden-names-file` for private pre-push scanning): **0 forbidden extensions, 0 macro/credential leaks, 0 `vcc` imports, 0 unallowlisted local paths, 0 AI clichés, `2,340/2,340` public-safe registry invariant OK** (`15` per-letter `D/E/F` basal/forecast entries stripped).
- [x] Draft metadata ready: `CITATION.cff`, `.zenodo.json`, `LICENSE`, `LICENSE-DATA-CC-BY-4.0.txt`, `LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt`.

## 2. Human-Author Decisions Required Before Making Public (`PUB-D031` / `Fork A6`)
1. **Code licence (`LICENSE`):** Replace placeholder with confirmed full text (**MIT** recommended vs Apache-2.0) and add copyright year + holder(s).
2. **Data & weight licence partition (`LICENSE-DATA-CC-BY-4.0.txt` & `LICENSE-WEIGHTS-CC-BY-NC-SA-4.0.txt`):** Confirm `CC BY 4.0` for original figure CSVs/manifests and `CC BY-NC-SA 4.0` for weights; resolve `KOLF` conflict #2 and confirm Arc Terms of Use compliance.
3. **Authorship & metadata (`pyproject.toml`, `CITATION.cff`, `.zenodo.json`):** Confirm affiliations, ORCIDs, author order (**Moutaz Helal**, **Angela Riedel**), and remove `[AUTHOR TO CONFIRM]` / `DRAFT` markers.
4. **OSF embargoes (`osf.io/fum8c`, `osf.io/ysm5p`, `osf.io/a5gsy`, `osf.io/7nf9v`):** Keep all four embargoed to `31 December 2027` or explicitly lift selected ones (irreversible).
5. **Maintenance pledge:** Confirm intended post-publication maintenance level (e.g., archival bug-fix only vs active maintenance).

## 3. Exact Three-Step Public Release Flow (Only After Author Go)
1. Replace the placeholders above, and re-run `pytest -q tests`, `python3 examples/run_toy_benchmark.py`, `python3 figures/plot_thp1_figure.py`, and `python3 scripts/audit_public_release.py --forbidden-names-file /path/outside/repo/sealed_names.txt`.
2. Push a clean tagged release (`v1.0.0`) from `release/tether-crispri-public/` to your chosen public GitHub URL (e.g., `github.com/CodinGenes/tether-crispri` or `github.com/moutazhelal/tether-crispri`).
3. Mint the versioned **Zenodo DOI** from that GitHub tag, paste the GitHub URL + Zenodo DOI + confirmed licences into `bioRxiv v1` `Declarations and Availability`, and re-log final SHA-256s in `project/assistance-log.md`.
