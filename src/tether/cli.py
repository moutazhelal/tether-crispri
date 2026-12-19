"""Command-line interface for `tether-crispri` (`tether = tether.cli:main`)."""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

from .calibrate import calibrate_pilot
from .corrector import DEFAULT_SAME_LINE_PAIRS, CorrectorBundle, fit_corrector
from .pool import DEFAULT_SD_FLOOR, G_CPM, LibraryTable, SourceTable, build_library_table, load_source_table
from .predict import MODE_DEFAULT_CALIBRATION, predict_context, run_synthetic_smoke
from .score import score_predictions, split_half_drf


def _load_source_manifest(
    manifest_path: Path,
    gate: np.ndarray,
    exact_frozen: bool,
    sd_floor: float,
    genes: list[str] | None = None,
    keep_sources: bool = True,
):
    spec = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources: list[SourceTable] = []
    libs: list[LibraryTable] = []
    for entry in spec["sources"]:
        p = Path(entry["path"])
        if not p.is_absolute():
            p = (manifest_path.parent / p).resolve()
        src = load_source_table(
            p,
            name=entry["name"],
            study=entry.get("study", entry["name"]),
            license_tier=entry.get("license_tier", "open"),
            genes=genes,
            fmt=entry.get("format"),
        )
        libs.append(build_library_table(src, gate=gate, shrink=True, exact_frozen=exact_frozen, sd_floor=sd_floor))
        if keep_sources:
            sources.append(src)
    return sources, libs


def _load_own_alias_file(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: expected JSON object mapping target symbol -> axis gene symbol")
    if "map" in obj:
        if not isinstance(obj["map"], dict):
            raise ValueError(
                f"{path}: key 'map' must be a JSON object mapping target symbol -> axis gene symbol, "
                f"got {type(obj['map']).__name__}"
            )
        mapping = obj["map"]
    else:
        mapping = obj
    for k, v in mapping.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(
                f"{path}: expected string target -> string axis gene symbol entries, got {k!r}: {type(v).__name__}"
            )
    return {str(k): str(v) for k, v in mapping.items()}


def _load_gate_file(path: Path) -> np.ndarray:
    obj = np.load(path, allow_pickle=True)
    if isinstance(obj, np.ndarray):
        return obj.astype(bool)
    if "gate" in obj.files:
        return obj["gate"].astype(bool)
    raise ValueError(f"{path}: expected boolean array or archive containing key 'gate'")


def _parse_same_line_pairs(raw: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"--same-line entry {tok!r} must have form 'CTX_A:CTX_B'")
        a, b = tok.split(":", 1)
        pairs.append((a.strip(), b.strip()))
    return pairs


def _cmd_fit(args: argparse.Namespace) -> int:
    genes: list[str]
    gate: np.ndarray | None = None
    if args.controls is not None:
        ctrl = np.load(args.controls, allow_pickle=True)
        genes = [str(g) for g in ctrl["genes"]]
        if "gate" in ctrl.files:
            gate = ctrl["gate"].astype(bool)
    elif args.genes is not None:
        genes = [ln.strip() for ln in args.genes.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        raise ValueError("fit requires --controls (containing 'genes') or --genes")

    if args.gate is not None:
        gate = _load_gate_file(args.gate)
    if gate is None:
        raise ValueError("fit requires an explicit union 5-CPM gate via --gate or key 'gate' in --controls")

    exact_frozen = not args.apply_sd_floor
    _sources, libs = _load_source_manifest(
        args.sources, gate=gate, exact_frozen=exact_frozen, sd_floor=args.sd_floor, genes=genes, keep_sources=False
    )
    same_pairs = _parse_same_line_pairs(args.same_line)
    own_alias = _load_own_alias_file(args.own_alias)
    if args.exclude_own and args.own_alias is None:
        warnings.warn(
            "tether fit: --exclude-own is enabled (the default) without --own-alias; renamed target symbols "
            "(e.g. HGNC aliases) not present verbatim on the gene axis will not be excluded. "
            "Frozen Tether-v2 (wmse_on_all) was trained with the HGNC alias map loaded automatically; "
            "pass --own-alias <map> to follow that recipe.",
            UserWarning,
            stacklevel=3,
        )
    elif args.exclude_own and not own_alias:
        warnings.warn(
            f"tether fit: --own-alias ({args.own_alias}) loaded an empty alias map under --exclude-own; "
            "renamed target symbols (e.g. HGNC aliases) not present verbatim on the gene axis will not be excluded. "
            "Frozen Tether-v2 (wmse_on_all) was trained with the HGNC alias map loaded automatically; "
            "pass --own-alias <map> with alias entries to follow that recipe.",
            UserWarning,
            stacklevel=3,
        )
    elif not args.exclude_own and args.own_alias is not None:
        warnings.warn(
            f"tether fit: --own-alias ({args.own_alias}) was passed alongside --no-exclude-own "
            "and will be ignored because own-gene exclusion is disabled.",
            UserWarning,
            stacklevel=3,
        )
    bundle = fit_corrector(
        train_libs=libs,
        gate=gate,
        genes=genes,
        train_loss=args.train_loss,
        exclude_own=args.exclude_own,
        gain_band=args.gain_band,
        resid_cap=args.resid_cap,
        lam=args.lam,
        norm_target=args.norm_target,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        train_perts=args.train_perts,
        seed=args.seed,
        same_line_pairs=same_pairs,
        same_study_exclude=args.same_study_exclude,
        own_alias=own_alias,
        blind_dest=args.blind_dest,
        device=args.device,
    )
    bundle.save(args.out)
    print(
        f"Wrote {args.out}: loss={bundle.train_loss}, exclude_own={bundle.exclude_own}, "
        f"sources={len(libs)}, params={sum(p.numel() for p in bundle.model.parameters())}"
    )
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    ctrl = np.load(args.controls, allow_pickle=True)
    dest_basal = np.asarray(ctrl["basal"], dtype=np.float64)
    genes = [str(g) for g in ctrl["genes"]]
    if args.gate is not None:
        gate = _load_gate_file(args.gate)
    elif "gate" in ctrl.files:
        gate = ctrl["gate"].astype(bool)
    elif args.allow_dest_basal_gate:
        gate = dest_basal > G_CPM
    else:
        raise ValueError(
            "predict requires an explicit union 5-CPM gate via --gate or key 'gate' in --controls "
            "(build with union_cpm_gate, or pass --allow-dest-basal-gate explicitly)."
        )
    dest_avail = ctrl["avail"].astype(bool) if "avail" in ctrl.files else None
    targets = [ln.strip() for ln in args.targets.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if args.apply_sd_floor and args.exact_frozen:
        raise ValueError("Cannot specify both --apply-sd-floor and --exact-frozen.")
    exact_frozen = not args.apply_sd_floor

    sources, libs = _load_source_manifest(
        args.sources, gate=gate, exact_frozen=exact_frozen, sd_floor=args.sd_floor, genes=genes
    )
    corrector_libs: list[LibraryTable] | None = None
    if args.corrector_sources is not None:
        _, corrector_libs = _load_source_manifest(
            args.corrector_sources, gate=gate, exact_frozen=exact_frozen, sd_floor=args.sd_floor, genes=genes
        )
    else:
        spec = json.loads(args.sources.read_text(encoding="utf-8"))
        for entry in spec["sources"]:
            if "added" in entry and not isinstance(entry["added"], bool):
                raise ValueError(f"Source manifest entry {entry.get('name')!r}: 'added' must be a boolean.")
        if any(entry.get("added", False) for entry in spec["sources"]):
            base_names = {entry["name"] for entry in spec["sources"] if not entry.get("added", False)}
            if not base_names:
                raise ValueError("Source manifest marks every source as added=True; base corrector pool is empty.")
            corrector_libs = [L for L in libs if L.name in base_names]
    default_opt, default_a = MODE_DEFAULT_CALIBRATION[args.mode]
    opt_val = default_opt if args.opt is None else args.opt
    a_val = default_a if args.a is None else args.a
    corrector = CorrectorBundle.load(args.checkpoint) if args.checkpoint else None
    res = predict_context(
        sources=sources,
        libs=libs,
        dest_basal_cpm=dest_basal,
        targets=targets,
        genes=genes,
        gate=gate,
        mode=args.mode,
        corrector=corrector,
        corrector_libs=corrector_libs,
        dest_avail=dest_avail,
        opt=opt_val,
        a=a_val,
        b=args.b,
        exact_frozen=exact_frozen,
        sd_floor=args.sd_floor,
        allow_single_pool=bool(args.allow_single_pool),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as fh:
        np.savez_compressed(
            fh,
            targets=np.asarray(res.targets, dtype=object),
            genes=np.asarray(res.genes, dtype=object),
            pred=res.pred.astype(np.float32),
            defined=res.defined,
            missing_targets=np.asarray(res.missing_targets, dtype=object),
            mode=res.mode,
            opt=res.opt,
            a=res.a,
            b=res.b,
            rho=res.rho,
            sources_used=np.asarray(res.sources_used, dtype=object),
        )
    miss_msg = f", missing={len(res.missing_targets)}" if res.missing_targets else ""
    print(f"Wrote {args.out}: mode={res.mode}, targets={len(res.targets)}, sources={len(res.sources_used)}{miss_msg}")
    return 0


def _cmd_calibrate_pilot(args: argparse.Namespace) -> int:
    truth = np.load(args.pilot_truth, allow_pickle=True)
    basis = np.load(args.basis, allow_pickle=True)
    res = calibrate_pilot(
        Y_pilot=truth["y"],
        G_pilot=truth["G"].astype(bool),
        shared_pilot=basis["shared"],
        option_rows_pilot=basis["option_rows"],
        b1a_pilot=basis["b1a"] if "b1a" in basis.files else None,
        ref_opt_a=(args.ref_opt, args.ref_a),
        two_scalar=args.two_scalar,
        r6_guard=args.r6_guard,
    )
    payload = {
        "opt": res.opt,
        "shrink": list(res.shrink) if res.shrink is not None else None,
        "a": res.a,
        "b": res.b,
        "fallback": res.fallback,
        "binding": res.binding,
        "d_pilot": res.d_pilot,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    pred_d = np.load(args.pred, allow_pickle=True)
    truth_d = np.load(args.truth, allow_pickle=True)
    P = pred_d["pred"]
    Y = truth_d["y"]
    G = truth_d["G"].astype(bool)
    B = np.load(args.baseline, allow_pickle=True)["pred"] if args.baseline else None
    rep = score_predictions(P, Y, G, baseline_preds=B)
    if args.half_b:
        hb = np.load(args.half_b, allow_pickle=True)
        rep["split_half_drf"] = split_half_drf(Y, hb["y"], G)
    summary = {k: v for k, v in rep.items() if k != "per_target"}
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_smoke_test(args: argparse.Namespace) -> int:
    rep = run_synthetic_smoke()
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(
            f"tether smoke-test PASS in {rep['wall_sec']:.2f}s | "
            f"MLP params={rep['param_count']} | "
            f"v2 d_rel(WMSE-pb)={rep['scores_summary']['v2']['d_rel_wmse_pb']:+.4f} | "
            f"cpool-open sources={len(rep['cpool_open_sources'])}/{len(rep['cpool_sources'])} | "
            f"DRF={rep['split_half_drf_wmse_median']:+.3f} | "
            f"sd_floor_warned={rep['sd_floor_warned']}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tether", description="tether-crispri CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fit = sub.add_parser("fit", help="Fit the 11->64->64->2 bounded MLP residual corrector")
    p_fit.add_argument("--sources", type=Path, required=True, help="JSON source manifest")
    p_fit.add_argument("--controls", type=Path, default=None, help="Controls archive providing 'genes' and optionally 'gate'")
    p_fit.add_argument("--genes", type=Path, default=None, help="Text file with one gene symbol per line (if --controls omitted)")
    p_fit.add_argument("--gate", type=Path, default=None, help="Union 5-CPM boolean gate archive (key 'gate')")
    p_fit.add_argument("--train-loss", choices=("wmse", "cos"), default="wmse")
    p_fit.add_argument("--exclude-own", action=argparse.BooleanOptionalAction, default=True)
    p_fit.add_argument(
        "--own-alias",
        type=Path,
        default=None,
        help="JSON mapping renamed target symbols to axis gene symbols for --exclude-own (default None; frozen Tether-v2 (wmse_on_all) was trained with the HGNC alias map loaded automatically)",
    )
    p_fit.add_argument("--blind-dest", action="store_true")
    p_fit.add_argument(
        "--same-line",
        type=str,
        default=",".join(f"{a}:{b}" for a, b in DEFAULT_SAME_LINE_PAIRS),
        help="Comma-separated CTX_A:CTX_B same-line exclusion pairs (empty string for none)",
    )
    p_fit.add_argument("--same-study-exclude", action="store_true")
    p_fit.add_argument("--gain-band", type=float, default=0.25)
    p_fit.add_argument("--resid-cap", type=float, default=0.10)
    p_fit.add_argument("--lam", type=float, default=0.3)
    p_fit.add_argument("--norm-target", type=float, default=1.0)
    p_fit.add_argument("--epochs", type=int, default=6)
    p_fit.add_argument("--lr", type=float, default=2e-3)
    p_fit.add_argument("--batch-size", type=int, default=32)
    p_fit.add_argument("--train-perts", type=int, default=600)
    p_fit.add_argument("--seed", type=int, default=0)
    p_fit.add_argument("--device", type=str, default="cpu")
    p_fit.add_argument("--apply-sd-floor", action="store_true")
    p_fit.add_argument("--sd-floor", type=float, default=DEFAULT_SD_FLOOR)
    p_fit.add_argument("--out", type=Path, required=True, help="Output checkpoint path")

    p_pred = sub.add_parser("predict", help="Predict CRISPRi log2FC responses for an unperturbed cell type")
    p_pred.add_argument("--mode", choices=("cpool", "cpool-open", "v1", "v2"), default="cpool")
    p_pred.add_argument("--sources", type=Path, required=True, help="JSON source manifest")
    p_pred.add_argument(
        "--corrector-sources",
        type=Path,
        default=None,
        help="Base-pool JSON source manifest for mode='v2' MLP rows (required unless --sources marks added=true or --allow-single-pool)",
    )
    p_pred.add_argument(
        "--allow-single-pool",
        action="store_true",
        help="Explicitly allow single-pool mode='v2' without a base/extended split (non-V ablation only)",
    )
    p_pred.add_argument("--controls", type=Path, required=True, help="Unperturbed target-cell control archive (basal, genes[, gate])")
    p_pred.add_argument(
        "--gate",
        type=Path,
        default=None,
        help="Optional union 5-CPM boolean gate archive (key 'gate') overriding --controls",
    )
    p_pred.add_argument(
        "--allow-dest-basal-gate",
        action="store_true",
        help="Explicitly allow single-context control CPM > 5 mask when no union gate is given",
    )
    p_pred.add_argument("--targets", type=Path, required=True, help="Text file with one target symbol per line")
    p_pred.add_argument("--checkpoint", type=Path, default=None, help="Corrector checkpoint path (required for --mode v1 or v2)")
    p_pred.add_argument(
        "--opt",
        type=int,
        default=None,
        help="Shrinkage grid index (default per mode: 7, kappa=12, w0=0.05)",
    )
    p_pred.add_argument(
        "--a",
        type=float,
        default=None,
        help="Global amplitude scalar a (full-precision registry defaults: cpool/cpool-open=1.2377311505521127, v1=0.9902998026707895, v2=1.327768903792506)",
    )
    p_pred.add_argument("--b", type=float, default=1.0, help="Shared-part scalar b")
    p_pred.add_argument(
        "--apply-sd-floor",
        action="store_true",
        help="Opt-in: floor measured genes with MAD-based SD < --sd-floor (default warns on 0 < SD < --sd-floor without modifying SD)",
    )
    p_pred.add_argument(
        "--exact-frozen",
        action="store_true",
        help="Compatibility flag (unfloored frozen SD with warning-only guard is now the default)",
    )
    p_pred.add_argument("--sd-floor", type=float, default=DEFAULT_SD_FLOOR)
    p_pred.add_argument("--out", type=Path, required=True, help="Output archive path")

    p_pil = sub.add_parser("calibrate-pilot", help="Closed-form 10-20-target target cell type pilot calibration")
    p_pil.add_argument("--pilot-truth", type=Path, required=True, help="Pilot truth archive (y, G)")
    p_pil.add_argument("--basis", type=Path, required=True, help="Pilot basis archive (shared, option_rows[, b1a])")
    p_pil.add_argument("--ref-opt", type=int, default=7)
    p_pil.add_argument("--ref-a", type=float, default=MODE_DEFAULT_CALIBRATION["v2"][1])
    p_pil.add_argument("--two-scalar", action="store_true")
    p_pil.add_argument("--r6-guard", action=argparse.BooleanOptionalAction, default=True)
    p_pil.add_argument("--out", type=Path, required=True)

    p_sc = sub.add_parser("score", help="Evaluate predictions (WMSE-pb, MSE, NMAE, Direction REACH@90%%, DRF)")
    p_sc.add_argument("--pred", type=Path, required=True)
    p_sc.add_argument("--truth", type=Path, required=True)
    p_sc.add_argument("--baseline", type=Path, default=None)
    p_sc.add_argument("--half-b", type=Path, default=None, help="Optional second split-half truth archive for DRF")

    p_sm = sub.add_parser("smoke-test", help="Run deterministic <15s CPU synthetic end-to-end smoke pipeline")
    p_sm.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "fit":
        return _cmd_fit(args)
    if args.cmd == "predict":
        return _cmd_predict(args)
    if args.cmd == "calibrate-pilot":
        return _cmd_calibrate_pilot(args)
    if args.cmd == "score":
        return _cmd_score(args)
    if args.cmd == "smoke-test":
        return _cmd_smoke_test(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
