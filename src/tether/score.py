"""Evaluation metrics and split-half calibration diagnostics:
WMSE-pb, plain MSE, NMAE, Direction REACH@90%, and split-half DRF.
"""
from __future__ import annotations

import numpy as np


def _loo_median(V: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact leave-one-out median along axis 0 (stage_a.py:195-207)."""
    T = V.shape[0]
    order = np.argsort(V, axis=0, kind="stable")
    Sv = np.take_along_axis(V, order, axis=0)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(T)[:, None].repeat(V.shape[1], axis=1), axis=0)
    m = T - 1
    q1, q2 = (m - 1) // 2, m // 2
    v1 = np.where(q1 < rank, Sv[q1][None, :], Sv[q1 + 1][None, :])
    v2 = np.where(q2 < rank, Sv[q2][None, :], Sv[q2 + 1][None, :])
    return 0.5 * (v1 + v2), rank, Sv


def loo_median_mad(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact leave-one-out median and MAD along axis 0 (stage_a.py:210-230)."""
    Y = np.asarray(Y, dtype=np.float64)
    T = Y.shape[0]
    if T < 2:
        return np.zeros_like(Y, dtype=np.float64), np.zeros_like(Y, dtype=np.float64)
    med, rank, Sv = _loo_median(Y)
    m = T - 1
    q1, q2 = (m - 1) // 2, m // 2
    cands = [
        0.5 * (Sv[q1 + 1] + Sv[q2 + 1]),
        0.5 * (Sv[q1] + Sv[q2 + 1]),
        0.5 * (Sv[q1] + Sv[q2]),
    ]
    case = np.where(rank <= q1, 0, np.where(rank <= q2, 1, 2))
    mad = np.zeros_like(Y, dtype=np.float64)
    for j, c in enumerate(cands):
        sel = case == j
        if not sel.any():
            continue
        D = np.abs(Y - c[None, :])
        mj, _, _ = _loo_median(D)
        mad[sel] = mj[sel]
    return med, mad


def wmse_pb_weights(Y: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Pseudobulk WMSE-pb weights (stage_a.py:233-249):
        z = |y_t - median_{t'!=t} y| / (1.4826 * MAD_{t'!=t} + 0.05),
        min-max normalized over G(t), squared, normalized to sum 1.
    """
    Y = np.asarray(Y, dtype=np.float64)
    G = np.asarray(G, dtype=bool)
    T = Y.shape[0]
    W = np.zeros_like(Y, dtype=np.float64)
    med, mad = loo_median_mad(Y)
    for i in range(T):
        z = np.abs(Y[i] - med[i]) / (1.4826 * mad[i] + 0.05)
        g = G[i]
        if not g.any():
            continue
        s = z[g]
        lo, hi = float(s.min()), float(s.max())
        u = ((s - lo) / (hi - lo)) ** 2 if hi > lo else np.ones_like(s)
        tot = float(u.sum())
        W[i, g] = u / tot if tot > 0.0 else 1.0 / float(g.sum())
    return W


def plain_mse_loss(pred: np.ndarray, y: np.ndarray, g: np.ndarray) -> float:
    g_mask = np.asarray(g, dtype=bool)
    if not g_mask.any():
        return float("nan")
    e = (np.asarray(pred, dtype=np.float64)[g_mask] - np.asarray(y, dtype=np.float64)[g_mask]) ** 2
    return float(e.mean())


def wmse_pb_loss(pred: np.ndarray, y: np.ndarray, g: np.ndarray, w: np.ndarray) -> float:
    g_mask = np.asarray(g, dtype=bool)
    if not g_mask.any():
        return float("nan")
    e = (np.asarray(pred, dtype=np.float64)[g_mask] - np.asarray(y, dtype=np.float64)[g_mask]) ** 2
    return float(np.sum(np.asarray(w, dtype=np.float64)[g_mask] * e))


def nmae(pred: np.ndarray, y: np.ndarray, g: np.ndarray) -> float:
    """Normalized Mean Absolute Error: mean(|pred - y|) / mean(|y|) over G."""
    g_mask = np.asarray(g, dtype=bool)
    if not g_mask.any():
        return float("nan")
    p = np.asarray(pred, dtype=np.float64)[g_mask]
    t = np.asarray(y, dtype=np.float64)[g_mask]
    denom = float(np.mean(np.abs(t)))
    if denom <= 0.0:
        return float("nan")
    return float(np.mean(np.abs(p - t)) / denom)


def direction_reach_at_90(pred: np.ndarray, y: np.ndarray, g: np.ndarray, quantile: float = 0.90) -> float:
    """Direction REACH@90%: sign agreement on top-magnitude true genes (|y| >= q_90(|y|) over G)."""
    g_mask = np.asarray(g, dtype=bool)
    if not g_mask.any():
        return float("nan")
    p = np.asarray(pred, dtype=np.float64)[g_mask]
    t = np.asarray(y, dtype=np.float64)[g_mask]
    abs_t = np.abs(t)
    thr = float(np.quantile(abs_t, quantile))
    top = (abs_t >= thr) & (abs_t > 0.0)
    if not top.any():
        return float("nan")
    return float(np.mean(np.sign(p[top]) == np.sign(t[top])))


def split_half_drf(
    Y_half_a: np.ndarray,
    Y_half_b: np.ndarray,
    G: np.ndarray,
    baseline_b: np.ndarray | None = None,
    calibration_bar: float = 0.20,
) -> dict:
    """Split-half dynamic-range fraction (DRF) diagnostic for WMSE-pb and plain MSE.

    Computes DRF = 1 - L(half_A, half_B) / L(baseline_B, half_B), evaluating duplicate
    half A and `baseline_b` against assessment half B (matching manuscript Methods).
    Defaults `baseline_b` to `PanelMean_B` (across-target mean of `Y_half_b`).
    A screen is flagged `calibrated` when median WMSE-pb DRF >= 0.20.
    """
    YA = np.asarray(Y_half_a, dtype=np.float64)
    YB = np.asarray(Y_half_b, dtype=np.float64)
    Gm = np.asarray(G, dtype=bool)
    if baseline_b is None:
        base = np.broadcast_to(YB.mean(axis=0, keepdims=True), YB.shape)
    else:
        base = np.broadcast_to(np.asarray(baseline_b, dtype=np.float64), YB.shape)

    W = wmse_pb_weights(YB, Gm)
    out: dict[str, dict] = {}
    for metric in ("wmse_pb", "mse"):
        drfs = []
        for i in range(YB.shape[0]):
            if metric == "wmse_pb":
                ltd = wmse_pb_loss(YA[i], YB[i], Gm[i], W[i])
                lbase = wmse_pb_loss(base[i], YB[i], Gm[i], W[i])
            else:
                ltd = plain_mse_loss(YA[i], YB[i], Gm[i])
                lbase = plain_mse_loss(base[i], YB[i], Gm[i])
            drfs.append(1.0 - ltd / lbase if (np.isfinite(lbase) and lbase > 0.0) else float("nan"))
        arr = np.asarray(drfs, dtype=np.float64)
        med = float(np.nanmedian(arr))
        out[metric] = {
            "median_drf": med,
            "mean_drf": float(np.nanmean(arr)),
            "frac_positive": float(np.nanmean(arr > 0.0)),
            "calibrated": bool(np.isfinite(med) and med >= calibration_bar),
            "per_target": arr.tolist(),
        }
    return out


def score_predictions(
    preds: np.ndarray,
    Y_true: np.ndarray,
    G: np.ndarray,
    baseline_preds: np.ndarray | None = None,
) -> dict:
    """Compute per-target and mean WMSE-pb, plain MSE, NMAE, Direction REACH@90%, and optional d_rel."""
    P = np.asarray(preds, dtype=np.float64)
    Y = np.asarray(Y_true, dtype=np.float64)
    Gm = np.asarray(G, dtype=bool)
    W = wmse_pb_weights(Y, Gm)

    wmse_vals, mse_vals, nmae_vals, reach_vals = [], [], [], []
    for i in range(Y.shape[0]):
        wmse_vals.append(wmse_pb_loss(P[i], Y[i], Gm[i], W[i]))
        mse_vals.append(plain_mse_loss(P[i], Y[i], Gm[i]))
        nmae_vals.append(nmae(P[i], Y[i], Gm[i]))
        reach_vals.append(direction_reach_at_90(P[i], Y[i], Gm[i]))

    res = {
        "n_targets": int(Y.shape[0]),
        "wmse_pb": float(np.nanmean(wmse_vals)),
        "mse": float(np.nanmean(mse_vals)),
        "nmae": float(np.nanmean(nmae_vals)),
        "direction_reach_90": float(np.nanmean(reach_vals)),
        "per_target": {
            "wmse_pb": wmse_vals,
            "mse": mse_vals,
            "nmae": nmae_vals,
            "direction_reach_90": reach_vals,
        },
    }

    if baseline_preds is not None:
        B = np.asarray(baseline_preds, dtype=np.float64)
        b_wmse = [wmse_pb_loss(B[i], Y[i], Gm[i], W[i]) for i in range(Y.shape[0])]
        b_mse = [plain_mse_loss(B[i], Y[i], Gm[i]) for i in range(Y.shape[0])]
        mean_bw = float(np.nanmean(b_wmse))
        mean_bm = float(np.nanmean(b_mse))
        res["d_rel_wmse_pb"] = float((mean_bw - res["wmse_pb"]) / mean_bw) if mean_bw > 0 else float("nan")
        res["d_rel_mse"] = float((mean_bm - res["mse"]) / mean_bm) if mean_bm > 0 else float("nan")

    return res
