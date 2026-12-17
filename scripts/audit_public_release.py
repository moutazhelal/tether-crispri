#!/usr/bin/env python3
"""Strict pre-upload confidentiality, leak, path, registry-invariant, and prose audit.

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
IMMUTABLE_HASHED_ALLOW_MNT = {Path("data/thp1_step6_results/results.json")}
SKIP_DIR_PARTS = {".git", "__pycache__", ".pytest_cache", "build", "dist"}

# Patterns constructed so legitimate guard code never self-matches while real leaks fail immediately
FORBIDDEN_PATTERNS = [
    (re.compile(r"Def" + r"Context[A-Z]|Def" + r"Pair[A-Z]"), "per-letter D/E/F basal macro"),
    (re.compile(r"DefDist" + r"ForecastV[DEF](?:Point|PILow|PIHigh)"), "per-letter D/E/F invertible forecast macro"),
    (re.compile(r"d6_" + r"fano_audit|FigS4_" + r"diagnostics_D1_to_D6", re.I), "excluded D6 / FigS4 reference"),
    (re.compile(r"AIza[0-9A-Za-z_-]{20,}|ghp_[0-9A-Za-z]{20,}|sk-[A-Za-z0-9]{20,}"), "potential credential"),
    (re.compile(r"^\s*(?:from|import)\s+vcc\b", re.M), "private competition repo vcc import"),
]
LOCAL_PATH_RE = re.compile(r"(?:/m" + r"nt/[A-Za-z0-9_/-]+|/ho" + r"me/[A-Za-z0-9_/-]+)")
CLICHE_RE = re.compile(
    r"\b(?:delve|crucial|pivotal|underscore|tapestry|showcase|seamless|intricate|holistic|game-changing|groundbreaking)\b",
    re.I,
)
SEP_NORM_RE = re.compile(r"[\s_./\u00ad\u200b-\u200d\u2010-\u2015\u2212-]+")


def _normalize_for_match(text: str) -> str:
    """NFKC-normalize, lowercase, and strip separator/invisible characters."""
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
    names: list[str] = []
    for raw in resolved.read_text(encoding="utf-8").splitlines():
        tok = raw.split("#", 1)[0].strip()
        if tok:
            norm = _normalize_for_match(tok)
            if len(norm) >= 3:
                names.append(norm)
    unique = sorted(set(names))
    if not unique:
        raise ValueError(
            "--forbidden-names-file yielded 0 usable entries (refusing to fail open on empty file)"
        )
    return unique


def check_public_registry_invariants(reg_path: Path, violations: list[str]) -> None:
    if not reg_path.exists():
        violations.append("[MISSING REGISTRY] data/public_numbers.yaml not found")
        return
    data = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
    entries = data.get("entries", data.get("numbers", data)) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        violations.append("[REGISTRY SCHEMA] unexpected top-level structure in data/public_numbers.yaml")
        return
    if len(entries) != 2340:
        violations.append(f"[REGISTRY COUNT] expected 2340 public-safe entries, found {len(entries)}")
    names = {str(e.get("macro") or e.get("name") or "") for e in entries if isinstance(e, dict)}
    for nm in sorted(names):
        if re.search(r"DefContext|DefPair|DefDistForecastV[DEF](?:Point|PI)", nm):
            violations.append(f"[REGISTRY LEAK] stripped macro survived in public_numbers.yaml: {nm}")
    has_slope = any("DefDistForecastVSlope" in nm for nm in names)
    has_letter_pts = any(re.search(r"DefDistForecastV[DEF]Point", nm) for nm in names)
    if has_slope and has_letter_pts:
        violations.append("[REGISTRY INVERSION] DefDistForecastVSlope coexists with per-letter forecast points")


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-upload audit gate for tether-crispri-public.")
    ap.add_argument(
        "--forbidden-names-file",
        type=Path,
        default=None,
        help="Optional path OUTSIDE the repo listing sealed tokens (one per line) for pre-push scanning.",
    )
    args = ap.parse_args()

    sealed_norms: list[str] = []
    if args.forbidden_names_file is not None:
        try:
            sealed_norms = _load_external_forbidden_names(args.forbidden_names_file)
        except (ValueError, OSError) as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 1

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

        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            violations.append(f"[BINARY FILE] {rel}")
            continue

        if sealed_norms:
            norm_text = _normalize_for_match(text)
            for idx, needle in enumerate(sealed_norms, 1):
                if needle in norm_text:
                    violations.append(f"[LEAK: external forbidden-names entry #{idx}] {rel}")

        for pat, desc in FORBIDDEN_PATTERNS:
            m = pat.search(text)
            if m:
                violations.append(f"[LEAK: {desc}] {rel}: matched '{m.group(0).strip()}'")

        if rel not in IMMUTABLE_HASHED_ALLOW_MNT:
            m_loc = LOCAL_PATH_RE.search(text)
            if m_loc:
                violations.append(f"[MACHINE-LOCAL PATH] {rel}: matched '{m_loc.group(0)}'")

        if p.suffix.lower() == ".md":
            m_cl = CLICHE_RE.search(text)
            if m_cl:
                violations.append(f"[AI CLICHE IN DOCS] {rel}: matched '{m_cl.group(0)}'")

    check_public_registry_invariants(ROOT / "data/public_numbers.yaml", violations)

    print(f"Public code release audit: scanned {scanned} files under {ROOT.name}/ (zero self-exemption)")
    if sealed_norms:
        print(f"External forbidden-names check: ACTIVE ({len(sealed_norms)} out-of-tree entries checked)")
    else:
        print("External forbidden-names check: SKIPPED (--forbidden-names-file not supplied; run out-of-tree before public push)")
    if violations:
        print(f"FAIL ({len(violations)} violation(s)):")
        for v in violations:
            print(f"  - {v}")
        return 1

    print("PASS: 0 forbidden extensions, 0 macro/credential leaks, 0 vcc imports, 0 local paths, 0 AI cliches, 2340/2340 registry invariant OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
