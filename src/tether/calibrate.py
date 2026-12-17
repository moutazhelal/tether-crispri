"""Nested out-of-study (opt, a) calibration and Row 818 closed-form 10-20-target
destination pilot amplitude calibration (with optional R6 plain-MSE guard).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence, TypeVar

import numpy as np

from .pool import SHRINK_GRID
from .score import wmse_pb_weights

R6_THRESHOLD = -0.005
B_GRID: list[float] = [round(0.80 + 0.02 * i, 2) for i in range(71)]

# Standard source-name -> cell-line map matching stage_a.FAMILY and v2cand_core_x.ROW785_ADDED
# (note: VIP / VIPerturb is a K562 line and is excluded whenever Replogle is held out).
DEFAULT_SOURCE_LINES: dict[str, str] = {
    "HCT116": "HCT116",
    "HEK293T": "HEK293T",
    "K562": "K562",
    "RPE1": "RPE1",
    "HepG2": "HepG2",
    "Jurkat": "Jurkat",
    "KOLF": "KOLF",
    "H1": "H1",
    "H1R": "H1",
    "CD4_Rest": "CD4",
    "CD4_8h": "CD4",
    "CD4_48h": "CD4",
    "VIP": "K562",
    "DLD1": "DLD-1",
    "TELO": "teloHAEC",
}

_PoolItemT = TypeVar("_PoolItemT")


def exclude_holdout_sources(
    items: Sequence[_PoolItemT],
    held_out_study: str,
    held_out_lines: Sequence[str] | None = None,
    source_lines: Mapping[str, str] | None = None,
) -> list[_PoolItemT]:
    """Filter a pool of SourceTable / LibraryTable objects for a held-out study, dropping both
    same-study sources and any cross-study source sharing a scored cell line (e.g., VIPerturb
    `VIP` shares `K562` and leaves whenever `Replogle` is held out; `v2cand_core_x.py:13-22,65-73,135-138`).
    """
    line_map = dict(DEFAULT_SOURCE_LINES)
    if source_lines is not None:
        line_map.update({str(k): str(v) for k, v in source_lines.items()})
    blocked_lines: set[str] = set()
    if held_out_lines is not None:
        blocked_lines.update(str(x) for x in held_out_lines)
    if held_out_study == "Replogle":
        blocked_lines.update({"K562", "RPE1"})
    for it in items:
        if getattr(it, "study", None) == held_out_study:
            name = str(getattr(it, "name"))
            blocked_lines.add(line_map.get(name, name))
    out: list[_PoolItemT] = []
    for it in items:
        name = str(getattr(it, "name"))
        study = getattr(it, "study", None)
        line = line_map.get(name, name)
        if study == held_out_study or line in blocked_lines:
            continue
        out.append(it)
    return out


@dataclass(frozen=True)
class CalibrationResult:
    """Nested or global (opt_idx, shrink_params, a[, b]) calibration."""

    opt: int
    shrink: tuple[float, float] | None
    a: float
    loss: float
    b: float = 1.0
    objective: str = "matched"


@dataclass(frozen=True)
class PilotCalibrationResult:
    """Row 818 pilot-only destination calibration result."""

    opt: int
    shrink: tuple[float, float] | None
    a: float
    b: float
    fallback: bool
    binding: bool | None
    d_pilot: float | None


def quadratic_loss(x: np.ndarray, a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Exact quadratic loss of y ~ b*s + a*u from sufficient statistics (A, B, C, S2, RS, SU)."""
    c = 1.0 - b
    A_, B_, C_, S2, RS, SU = (x[..., i] for i in range(6))
    return C_ + c * c * S2 + a * a * A_ + 2.0 * c * RS - 2.0 * a * B_ - 2.0 * a * c * SU


def compute_sufficient_stats(
    Y: np.ndarray,
    G: np.ndarray,
    W: np.ndarray,
    shared_rows: np.ndarray,
    option_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (Xw, Xp) of shape (n_targets, n_options, 6) for (A, B, C, S2, RS, SU).

    `option_rows` has shape (n_targets, n_options, n_genes) = rho * shrink(row, w_o).
    """
    Y = np.asarray(Y, dtype=np.float64)
    G = np.asarray(G, dtype=bool)
    W = np.asarray(W, dtype=np.float64)
    S = np.asarray(shared_rows, dtype=np.float64)
    U = np.asarray(option_rows, dtype=np.float64)
    n_t, n_opt, _ = U.shape
    Xw = np.zeros((n_t, n_opt, 6), dtype=np.float64)
    Xp = np.zeros((n_t, n_opt, 6), dtype=np.float64)

    for i in range(n_t):
        g = G[i]
        if not g.any():
            continue
        w = W[i, g]
        sh = S[i, g]
        r = Y[i, g] - sh
        ui = U[i][:, g]
        Xw[i, :, 0] = (w * ui * ui).sum(axis=1)
        Xw[i, :, 1] = (w * r * ui).sum(axis=1)
        Xw[i, :, 2] = float(np.sum(w * r * r))
        Xw[i, :, 3] = float(np.sum(w * sh * sh))
        Xw[i, :, 4] = float(np.sum(w * r * sh))
        Xw[i, :, 5] = (w * sh * ui).sum(axis=1)

        Xp[i, :, 0] = (ui * ui).mean(axis=1)
        Xp[i, :, 1] = (r * ui).mean(axis=1)
        Xp[i, :, 2] = float(np.mean(r * r))
        Xp[i, :, 3] = float(np.mean(sh * sh))
        Xp[i, :, 4] = float(np.mean(r * sh))
        Xp[i, :, 5] = (sh * ui).mean(axis=1)
    return Xw, Xp


def fit_global_calibration(
    study_option_abc: Mapping[str, np.ndarray],
    b1a_family_loss: Mapping[str, float] | None = None,
    objective: str = "matched",
    shrink_grid: Sequence[tuple[float, float] | None] = SHRINK_GRID,
) -> CalibrationResult:
    """Choose global (opt, a) minimizing WMSE-pb across calibration families.

    Matches `freeze.py:882-908`, `strict_audit.py:480-518`, and `r780_two_scalar.py:63-99`:
      - `objective="matched"` (default; used in frozen A3 row 740 and frozen V row 770b):
        weights each family `f` by `1 / b1a_family_loss[f]` before summing `(oA, oB, oC)`.
      - `objective="absolute"` (row 739 legacy): unweighted sum over families (`w_f = 1.0`).

    Each value in `study_option_abc` has shape `(n_options, 3)` containing the family's
    context-equal, target-equal mean `(oA, oB, oC)`.
    """
    if not study_option_abc:
        raise ValueError("study_option_abc must be non-empty")
    if objective not in ("matched", "absolute"):
        raise ValueError(f"objective must be 'matched' or 'absolute', got {objective!r}")
    if objective == "matched":
        if b1a_family_loss is None:
            raise ValueError(
                "objective='matched' requires b1a_family_loss (per-family B1a WMSE-pb loss); "
                "pass objective='absolute' only for row 739 unweighted calibration."
            )
        missing = [f for f in study_option_abc if f not in b1a_family_loss]
        if missing:
            raise KeyError(f"b1a_family_loss missing calibration families: {missing}")

    fams = sorted(study_option_abc)
    weights = {
        f: (1.0 / float(b1a_family_loss[f]) if objective == "matched" else 1.0)
        for f in fams
    }
    first = np.asarray(study_option_abc[fams[0]], dtype=np.float64)
    tot = np.zeros_like(first, dtype=np.float64)
    for f in fams:
        tot += weights[f] * np.asarray(study_option_abc[f], dtype=np.float64)

    best: tuple[float, int, float] | None = None
    for oi in range(tot.shape[0]):
        oA, oB, oC = float(tot[oi, 0]), float(tot[oi, 1]), float(tot[oi, 2])
        a = oB / oA if oA > 0.0 else 0.0
        loss = oC - 2.0 * a * oB + a * a * oA
        if best is None or loss < best[0]:
            best = (loss, oi, a)
    assert best is not None
    loss, oi, a = best
    return CalibrationResult(
        opt=int(oi),
        shrink=shrink_grid[oi],
        a=float(a),
        loss=float(loss),
        b=1.0,
        objective=objective,
    )


def fit_nested_calibration(
    study_option_abc: Mapping[str, np.ndarray],
    b1a_family_loss: Mapping[str, float] | None = None,
    objective: str = "matched",
    shrink_grid: Sequence[tuple[float, float] | None] = SHRINK_GRID,
) -> dict[str, CalibrationResult]:
    """Leave-one-study-out nested (opt, a) selection (`strict_audit.py:480-518`)."""
    studies = sorted(study_option_abc)
    if len(studies) < 2:
        raise ValueError("Nested out-of-study calibration requires at least 2 studies.")
    out: dict[str, CalibrationResult] = {}
    for held_out in studies:
        others = {s: study_option_abc[s] for s in studies if s != held_out}
        other_b1a = (
            {s: b1a_family_loss[s] for s in studies if s != held_out}
            if b1a_family_loss is not None
            else None
        )
        out[held_out] = fit_global_calibration(
            others,
            b1a_family_loss=other_b1a,
            objective=objective,
            shrink_grid=shrink_grid,
        )
    return out


def fit_calibration_from_stats(
    rows: Sequence[Mapping[str, object]],
    families: Sequence[str],
    options: Sequence[int] | None = None,
    objective: str = "matched",
    two_scalar: bool = False,
    eta: float = 0.0,
    shrink_grid: Sequence[tuple[float, float] | None] = SHRINK_GRID,
) -> CalibrationResult:
    """Exact matched/absolute one- or two-scalar calibration from per-(family, context, target, opt) rows.

    Matches `r780_two_scalar.choose2` (lines 63-99) and `strict_audit.choose` (lines 480-518) with
    family-equal, context-equal, target-equal weights `om = 1 / (n_t * n_c)`.
    """
    if objective not in ("matched", "absolute"):
        raise ValueError(f"objective must be 'matched' or 'absolute', got {objective!r}")
    if objective == "absolute" and (two_scalar or eta != 0.0):
        raise ValueError("two_scalar and eta != 0.0 are defined only for objective='matched'.")
    fam_set = set(families)
    sub = [r for r in rows if str(r["family"]) in fam_set]
    if not sub:
        raise ValueError("No rows match the requested calibration families.")

    # Compute n_t per (family, context, opt) and n_c per (family, opt)
    nt: dict[tuple[str, str, int], int] = {}
    fam_ctxs: dict[tuple[str, int], set[str]] = {}
    opts_present: set[int] = set()
    for r in sub:
        f = str(r["family"])
        c = str(r["context"])
        oi = int(r["opt"])
        opts_present.add(oi)
        nt[(f, c, oi)] = nt.get((f, c, oi), 0) + 1
        fam_ctxs.setdefault((f, oi), set()).add(c)

    opt_list = list(options) if options is not None else sorted(opts_present)
    min_opt = min(opts_present)

    # Family B1a denominators lw[f], lp[f] at min_opt (matching r780_two_scalar.py:69-70)
    lw: dict[str, float] = {}
    lp: dict[str, float] = {}
    if objective == "matched":
        for r in sub:
            oi = int(r["opt"])
            if oi != min_opt:
                continue
            f = str(r["family"])
            c = str(r["context"])
            om = 1.0 / (nt[(f, c, oi)] * len(fam_ctxs[(f, oi)]))
            lw[f] = lw.get(f, 0.0) + om * float(r["b1a_w"])
            if eta > 0.0:
                lp[f] = lp.get(f, 0.0) + om * float(r["b1a_p"])

    stat_keys = ("A", "B", "C", "S2", "RS", "SU") if two_scalar else ("A", "B", "C")
    totals: dict[int, dict[str, float]] = {oi: {k: 0.0 for k in stat_keys} for oi in opt_list}
    opt_set = set(opt_list)
    for r in sub:
        oi = int(r["opt"])
        if oi not in opt_set:
            continue
        f = str(r["family"])
        c = str(r["context"])
        om = 1.0 / (nt[(f, c, oi)] * len(fam_ctxs[(f, oi)]))
        if objective == "matched":
            kw = (1.0 - float(eta)) / float(lw[f])
            kp = (float(eta) / float(lp[f])) if eta > 0.0 else 0.0
        else:
            kw, kp = 1.0, 0.0
        for k in stat_keys:
            val = kw * float(r["w" + k]) + (kp * float(r["p" + k]) if kp > 0.0 else 0.0)
            totals[oi][k] += om * val

    best: tuple[float, int, float, float] | None = None
    for oi in opt_list:
        g = totals[oi]
        if two_scalar:
            M = np.array([[g["A"], -g["SU"]], [-g["SU"], g["S2"]]], dtype=np.float64)
            a_val, c_val = (float(v) for v in np.linalg.solve(M, np.array([g["B"], -g["RS"]], dtype=np.float64)))
            loss = float(
                g["C"]
                + c_val * c_val * g["S2"]
                + a_val * a_val * g["A"]
                + 2.0 * c_val * g["RS"]
                - 2.0 * a_val * g["B"]
                - 2.0 * a_val * c_val * g["SU"]
            )
        else:
            a_val = float(g["B"] / g["A"]) if g["A"] > 0.0 else 0.0
            c_val = 0.0
            loss = float(g["C"] - 2.0 * a_val * g["B"] + a_val * a_val * g["A"])
        if best is None or loss < best[0]:
            best = (loss, oi, a_val, c_val)
    assert best is not None
    loss, oi, a_val, c_val = best
    return CalibrationResult(
        opt=int(oi),
        shrink=shrink_grid[oi] if oi < len(shrink_grid) else None,
        a=float(a_val),
        loss=float(loss),
        b=float(1.0 - c_val),
        objective=objective,
    )


def _choose_unconstrained(Xw: np.ndarray, two_scalar: bool = False) -> tuple[int, float, float]:
    """Row 816 closed-form unconstrained pilot selection (r816_pilot.py:61-77)."""
    S = Xw.sum(axis=0)
    best: tuple[float, int, float, float] | None = None
    for o in range(S.shape[0]):
        A_, B_, _C, S2, RS, SU = S[o]
        a, b = (B_ / A_ if A_ > 0.0 else 0.0), 1.0
        if two_scalar:
            det = A_ * S2 - SU * SU
            if det > 1e-12 * max(A_ * S2, 1e-300):
                a = (B_ * S2 - RS * SU) / det
                b = 1.0 - (A_ * (-RS) + SU * B_) / det
        L = float(quadratic_loss(S[o], a, b))
        if best is None or L < best[0]:
            best = (L, o, float(a), float(b))
    assert best is not None
    return best[1], best[2], best[3]


def _choose_r6(
    Xw: np.ndarray,
    Xp: np.ndarray,
    b1a_plain_losses: np.ndarray,
    ref: tuple[int, float],
    two_scalar: bool = False,
    thr: float = R6_THRESHOLD,
    literal: bool = False,
) -> dict:
    """Row 817 / Row 818 R6 plain-MSE-guarded closed-form pilot selection (r817_pilot_r6.py:54-90)."""
    Sw, Sp = Xw.sum(axis=0), Xp.sum(axis=0)
    lref = float(quadratic_loss(Sp[ref[0]], ref[1], 1.0))
    lb1 = float(np.sum(b1a_plain_losses))
    tau = lref - thr * lb1
    bs = np.array(B_GRID if two_scalar else [1.0], dtype=np.float64)
    c = 1.0 - bs
    best: tuple[float, int, float, float] | None = None
    free: tuple[float, bool] | None = None

    for o in range(Sw.shape[0]):
        Aw, Bw, SUw = Sw[o][0], Sw[o][1], Sw[o][5]
        Ap, Bp, Cp, S2p, RSp, SUp = Sp[o]
        a = (Bw + c * SUw) / Aw if Aw > 0.0 else np.zeros_like(c)
        Lfree = quadratic_loss(Sw[o], a, bs)
        j = int(np.argmin(Lfree))
        if free is None or float(Lfree[j]) < free[0]:
            free = (float(Lfree[j]), bool(quadratic_loss(Sp[o], a[j], bs[j]) <= tau))

        if literal:
            ok = quadratic_loss(Sp[o], a, bs) <= tau
            aa = a
        else:
            beta = Bp + c * SUp
            gam = Cp + c * c * S2p + 2.0 * c * RSp
            if Ap > 0.0:
                disc = beta * beta - Ap * (gam - tau)
                ok = disc >= 0.0
                r = np.sqrt(np.where(ok, disc, 0.0))
                aa = np.clip(a, (beta - r) / Ap, (beta + r) / Ap)
            else:
                ok = gam <= tau
                aa = a

        L = np.where(ok, quadratic_loss(Sw[o], aa, bs), np.inf)
        i = int(np.argmin(L))
        if np.isfinite(L[i]) and (best is None or float(L[i]) < best[0]):
            best = (float(L[i]), o, float(aa[i]), float(bs[i]))

    fallback = best is None
    o, a_sel, b_sel = (int(ref[0]), float(ref[1]), 1.0) if fallback else best[1:]
    d_pilot = (lref - float(quadratic_loss(Sp[o], a_sel, b_sel))) / lb1 if lb1 > 0.0 else 0.0
    return {
        "opt": o,
        "a": a_sel,
        "b": b_sel,
        "fallback": fallback,
        "binding": (not free[1]) if free is not None else False,
        "d_pilot": float(d_pilot),
    }


def calibrate_pilot(
    Y_pilot: np.ndarray,
    G_pilot: np.ndarray,
    shared_pilot: np.ndarray,
    option_rows_pilot: np.ndarray,
    b1a_pilot: np.ndarray | None = None,
    ref_opt_a: tuple[int, float] = (7, 1.0),
    two_scalar: bool = False,
    r6_guard: bool = True,
    r6_thr: float = R6_THRESHOLD,
    literal: bool = False,
    shrink_grid: Sequence[tuple[float, float] | None] = SHRINK_GRID,
) -> PilotCalibrationResult:
    """Row 818 deployable pilot-only calibration on 10-20 measured destination pilot targets.

    Computes leave-one-out WMSE-pb weights strictly inside the pilot targets (never reading any
    non-pilot response), then chooses `(opt, a[, b])` in closed form with optional R6 plain-MSE guard.
    """
    Y_p = np.asarray(Y_pilot, dtype=np.float64)
    G_p = np.asarray(G_pilot, dtype=bool)
    if Y_p.shape[0] < 2:
        raise ValueError("calibrate_pilot requires at least 2 pilot targets to compute leave-one-out weights.")

    W_p = wmse_pb_weights(Y_p, G_p)
    Xw, Xp = compute_sufficient_stats(Y_p, G_p, W_p, shared_pilot, option_rows_pilot)

    if r6_guard:
        if b1a_pilot is None:
            raise ValueError("b1a_pilot predictions are required when r6_guard=True.")
        b1p = np.array(
            [
                float(np.mean((b1a_pilot[j, G_p[j]] - Y_p[j, G_p[j]]) ** 2))
                for j in range(Y_p.shape[0])
            ],
            dtype=np.float64,
        )
        ch = _choose_r6(Xw, Xp, b1p, ref=ref_opt_a, two_scalar=two_scalar, thr=r6_thr, literal=literal)
        opt = int(ch["opt"])
        return PilotCalibrationResult(
            opt=opt,
            shrink=shrink_grid[opt],
            a=float(ch["a"]),
            b=float(ch["b"]),
            fallback=bool(ch["fallback"]),
            binding=bool(ch["binding"]),
            d_pilot=float(ch["d_pilot"]),
        )

    opt, a_sel, b_sel = _choose_unconstrained(Xw, two_scalar=two_scalar)
    return PilotCalibrationResult(
        opt=int(opt),
        shrink=shrink_grid[opt],
        a=float(a_sel),
        b=float(b_sel),
        fallback=False,
        binding=None,
        d_pilot=None,
    )
