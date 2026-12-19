# Pre-Release Checklist (`v1.0.0rc1` -> `v1.0.0`)

This staging checklist tracks remaining author sign-off items before switching visibility to public and tagging `v1.0.0`. Remove this file at `v1.0.0` release.

## Automated Gates (Passing)
- [x] Standalone unit, guard, and diagnostics tests (`pytest -q tests`).
- [x] Fast CPU synthetic benchmark demo (`python3 examples/run_toy_benchmark.py`).
- [x] Standalone THP-1 figure regeneration (`python3 figures/plot_thp1_figure.py`): verifies all 4 SHA-256 digests and outputs vector PDF/SVG + 300-dpi PNG.
- [x] Confidentiality, credential, path, and hygiene audit (`python3 scripts/audit_public_release.py`).
- [x] Code (`MIT`), summary data (`CC BY 4.0`), and planned weights (`CC BY-NC-SA 4.0`) licences in place.

## Author Sign-Off Before Public `v1.0.0`
- [ ] Add author ORCIDs to `CITATION.cff` and `.zenodo.json` (and remove draft headers / `_status`).
- [ ] Confirm institutional copyright-holder wording with Angela Riedel / University Hospital Würzburg.
- [ ] Mint versioned Zenodo DOI upon tagging `v1.0.0` and populate `CITATION.cff` and `README.md`.
- [ ] Re-run `python3 scripts/audit_public_release.py --forbidden-names-file /path/outside/repo/sealed_names.txt` before making public.
- [ ] Delete `RELEASE_CHECKLIST.md` (and remove its links in `README.md`) right before tagging `v1.0.0`.
