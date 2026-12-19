#!/usr/bin/env python3
"""Strict pre-upload confidentiality, leak, path, summary-invariant, and hygiene audit.

Zero sealed identities — neither plaintext nor reversible hashes — are stored in this
repository. Pass `--forbidden-names-file /path/outside/repo.txt` (one token per line)
during private pre-push verification to scan normalized text for sealed names.
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_EXTS = {".npz", ".vcc", ".h5ad", ".pt", ".pth", ".pdf", ".env", ".key", ".pem"}
IMMUTABLE_HASHED_ALLOW = {
    Path("data/thp1_step6_results/results.json"),
    Path("data/thp1_step6_results/appendix_a_contrasts.json"),
    Path("data/thp1_step6_results/appendix_a_item4_spine.json"),
    Path("data/thp1_step6_results/appendix_a_item5_diagnostics.json"),
}
VISUAL_ASSETS_ALLOW = {
    Path("docs/assets/banner.svg"),
    Path("docs/assets/figure1_overview.png"),
    Path("docs/assets/figure3_thp1_preview.png"),
}
SKIP_DIR_PARTS = {".git", "__pycache__", ".pytest_cache", "build", "dist"}

FORBIDDEN_PATTERNS = [
    (re.compile(r"Def" + r"Context[A-Z]|Def" + r"Pair[A-Z]"), "per-letter D/E/F basal macro"),
    (re.compile(r"DefDist" + r"ForecastV[DEF](?:Point|PILow|PIHigh)"), "per-letter D/E/F invertible forecast macro"),
    (re.compile(r"d6_" + r"fano_audit|FigS4_" + r"diagnostics_D1_to_D6", re.I), "excluded D6 / FigS4 reference"),
    (re.compile(r"AIza[0-9A-Za-z_-]{20,}|ghp_[0-9A-Za-z]{20,}|sk-[A-Za-z0-9]{20,}"), "potential credential"),
    (re.compile(r"^\s*(?:from|import)\s+vcc\b", re.M), "private competition repo vcc import"),
    (re.compile(r"\bPUB-D\d{3}\b"), "internal decision ID (PUB-D*)"),
    (re.compile(r"\brow\s*(?:7[3-9]\d|8[0-7]\d)[a-z]?\b", re.I), "internal trial-ledger row number"),
]
LOCAL_PATH_RE = re.compile(r"(?:/m" + r"nt/[A-Za-z0-9_/-]+|/ho" + r"me/[A-Za-z0-9_/-]+)")
CLICHE_RE = re.compile(
    r"\b(?:delve|crucial|pivotal|underscore|tapestry|showcase|seamless|intricate|holistic|game-changing|groundbreaking)\b",
    re.I,
)
SEP_NORM_RE = re.compile(r"[\s_./\u00ad\u200b-\u200d\u2010-\u2015\u2212-]+")


def _normalize_for_match(text: str) -> str:
    return SEP_NORM_RE.sub("", unicodedata.normalize("NFKC", text)).lower()


def _should_skip(rel: Path) -> bool:
    if any(part in SKIP_DIR_PARTS or part.endswith(".egg-info") for part in rel.parts):
        return True
    if rel.parts[:2] == ("figures", "out"):
        return True
    return False


def _load_external_forbidden_names(path: Path) -> list[str]:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError:
        pass
    else:
        raise ValueError("--forbidden-names-file must point OUTSIDE the public repository tree")
    names = []
    for raw in resolved.read_text(encoding="utf-8").splitlines():
        tok = raw.split("#", 1)[0].strip()
        if tok:
            norm = _normalize_for_match(tok)
            if len(norm) >= 3:
                names.append(norm)
    unique = sorted(set(names))
    if not unique:
        raise ValueError("--forbidden-names-file yielded 0 usable entries")
    return unique


def check_summary_invariants(summary_path: Path, violations: list[str]) -> None:
    if not summary_path.exists():
        violations.append("[MISSING SUMMARY] data/manuscript_summary.yaml not found")
        return
    data = yaml.safe_load(summary_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        violations.append("[SUMMARY SCHEMA] unexpected top-level structure in data/manuscript_summary.yaml")
        return
    for req in ("cross_validation_6_families", "blind_hcasmc", "blind_thp1_lps", "transfer_boundaries_and_compute"):
        if req not in data:
            violations.append(f"[SUMMARY SECTION] missing required section {req}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-upload audit gate for tether-crispri.")
    ap.add_argument("--forbidden-names-file", type=Path, default=None)
    args = ap.parse_args()

    sealed_norms: list[str] = []
    if args.forbidden_names_file is not None:
        sealed_norms = _load_external_forbidden_names(args.forbidden_names_file)

    violations: list[str] = []
    scanned = 0

    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if _should_skip(rel):
            continue
        scanned += 1
        if p.suffix.lower() in FORBIDDEN_EXTS:
            violations.append(f"[FORBIDDEN EXT] {rel}")
            continue
        if rel in VISUAL_ASSETS_ALLOW and p.suffix.lower() == ".png":
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            violations.append(f"[BINARY FILE] {rel}")
            continue

        is_immutable_json = rel in IMMUTABLE_HASHED_ALLOW
        is_self = rel == Path("scripts/audit_public_release.py")

        if not is_self:
            for pat, label in FORBIDDEN_PATTERNS:
                if is_immutable_json and label in {"internal trial-ledger row number", "internal decision ID (PUB-D*)"}:
                    continue
                if pat.search(text):
                    violations.append(f"[{label}] {rel}")
            if not is_immutable_json and LOCAL_PATH_RE.search(text):
                violations.append(f"[LOCAL PATH] {rel}")

        if rel.suffix.lower() == ".md":
            m = CLICHE_RE.search(text)
            if m:
                violations.append(f"[PROSE CLICHE '{m.group(0)}'] {rel}")

        if sealed_norms:
            norm = _normalize_for_match(text)
            for sn in sealed_norms:
                if sn in norm:
                    violations.append(f"[SEALED TOKEN] {rel}")

    check_summary_invariants(ROOT / "data/manuscript_summary.yaml", violations)

    if violations:
        print(f"AUDIT FAILED ({len(violations)} violation(s) across {scanned} files):")
        for v in violations:
            print("  -", v)
        return 1
    print(f"AUDIT PASSED (0 violations across {scanned} files; manuscript_summary.yaml OK)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
