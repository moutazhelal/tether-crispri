#!/usr/bin/env python3
"""Render harmonized blind stimulated THP-1 macrophage 3-panel figure (Fig. 3, 178 x 144 mm).

Strict provenance & isolation:
  - Verifies exact SHA-256 digests of the four JSON summary files under
    `data/thp1_step6_results/` before plotting.
  - Uses Liberation Sans typography and the harmonized Muted Editorial palette
    matching the bioRxiv v1 manuscript figures.
  - Visually separates the three separately pre-registered primary test families
    (CPOOL, Tether-v1, Tether-v2) and marks metric-sign disagreements explicitly.

Outputs:
  - `figures/out/figure_thp1.{svg,pdf,png}`
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
THP1_DIR = ROOT / "data" / "thp1_step6_results"
OUT_DIR = ROOT / "figures" / "out"

EXPECTED_SHA256 = {
    "results.json": "3196c3d479e7a2ab6c36a75f51c27a62ee578d17fc30a2dd2b9236793b96ee15",
    "appendix_a_contrasts.json": "38248a7fe7bf789a44055413603c7b1fd041264dbe1297e04e1e317ce91bf882",
    "appendix_a_item4_spine.json": "ace836a23d7b64590a9f6fcb1363036a541df2bd845a09c182b9921ba699b513",
    "appendix_a_item5_diagnostics.json": "4a93c980146cf3be706e83e7e195f1ff8381193555d7e73f2e45363bb4659709",
}

MM = 1.0 / 25.4
FIG_W_MM = 178.0
FIG_H_MM = 144.0

# Harmonized Muted Editorial palette matching bioRxiv v1 manuscript figures
COL = {
    "V": "#35617E",        # slate-blue (Tether-v2)
    "V1": "#3E7C6B",       # sage-teal (Tether-v1)
    "CPOOL": "#5A6876",    # cool slate (CPOOL)
    "CPOOL15": "#2C3A47",  # deep charcoal (CPOOL-15)
    "RIDGE": "#7B5E8B",    # muted plum (Ridge)
    "EXT": "#B85A49",      # muted terracotta (alternative shrinkage methods)
    "AMBER": "#B5832D",    # ochre-amber (metric disagreement)
    "PASS": "#3B7A57",     # muted pine (Supported)
    "FAIL": "#A8443A",     # deep crimson-terracotta (Refuted / below chance)
    "INK": "#182026",
    "MUTED": "#5C6873",
    "GRID": "#E4E8EC",
    "BAND": "#F7EEDB",     # soft 2% margin tint
    "BG_RED": "#FBF0EE",
    "BG_AMBER": "#FDF7EB",
}


def _verify_and_load(name: str) -> dict:
    p = THP1_DIR / name
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    exp = EXPECTED_SHA256[name]
    if got != exp:
        raise RuntimeError(f"SHA-256 mismatch on {p}: got {got}, expected {exp}")
    return json.loads(p.read_text(encoding="utf-8"))


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.5,
        "legend.fancybox": False,
        "axes.edgecolor": "#A8B2BD",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def main() -> None:
    _setup_rc()
    res = _verify_and_load("results.json")
    app_c = _verify_and_load("appendix_a_contrasts.json")
    app_4 = _verify_and_load("appendix_a_item4_spine.json")
    app_5 = _verify_and_load("appendix_a_item5_diagnostics.json")

    fig = plt.figure(figsize=(FIG_W_MM * MM, FIG_H_MM * MM), dpi=300)

    n_t = res["n_evaluated"]
    med_g = int(round(res["G_size_median"]))
    med_neff = res["n_eff_median"]
    fig.suptitle(
        f"Blind 10x CRISPRi evaluation on stimulated THP-1 macrophages\n"
        f"n = {n_t} targets  |  median |G(t)| = {med_g:,}  |  median n_eff = {med_neff:,.1f}  |  dual-scorer parity = 0.0",
        fontsize=7.6,
        fontweight="bold",
        color=COL["INK"],
        x=0.5,
        y=0.982,
        linespacing=1.35,
    )

    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[1.12, 0.88],
        height_ratios=[1.05, 0.95],
        wspace=0.54,
        hspace=0.46,
        left=0.175,
        right=0.972,
        top=0.890,
        bottom=0.145,
    )

    # Panel a: Three separate pre-registered primary test families
    ax_a = fig.add_subplot(gs[:, 0])
    conf = res["confirmatory"]

    rows_a = [
        ("CPOOL primary family", None, None, None, None),
        ("CPOOL vs MeanPool", conf["Family_P"]["root_vs_B1a"], COL["CPOOL"], True, "Supported"),
        ("CPOOL vs PanelMean", conf["Family_P"]["companion_vs_PM"], COL["CPOOL"], False, "Inconclusive"),
        ("CPOOL vs NoChange", conf["Family_P"]["companion_vs_B0"], COL["CPOOL"], False, "Supported"),
        ("Tether-v1 primary family", None, None, None, None),
        ("Tether-v1 vs MeanPool", conf["Family_A3"]["root_vs_B1a"], COL["V1"], True, "Supported"),
        ("Tether-v1 vs PanelMean", conf["Family_A3"]["companion_vs_PM"], COL["V1"], False, "Inconclusive"),
        ("Tether-v1 vs NoChange", conf["Family_A3"]["companion_vs_B0"], COL["V1"], False, "Supported"),
        ("Tether-v2 primary family", None, None, None, None),
        ("Tether-v2 vs MeanPool", conf["Family_V"]["root_vs_B1a"], COL["V"], True, "Supported"),
        ("Tether-v2 vs PanelMean", conf["Family_V"]["companion_vs_PM"], COL["V"], False, "Supported"),
        ("Tether-v2 vs NoChange", conf["Family_V"]["companion_vs_B0"], COL["V"], False, "Supported"),
        ("Tether-v2 vs Tether-v1 (0%)", conf["Family_V"]["T3-V"], COL["V"], False, "Supported"),
        ("Tether-v2 vs Ridge", conf["Family_V"]["T2-V"], COL["FAIL"], False, "Refuted*"),
    ]

    n_rows_a = len(rows_a)
    y_pos_a = np.arange(n_rows_a)[::-1]

    ax_a.axvline(0.0, color="#64748b", lw=0.8, ls="-", zorder=1)
    ax_a.axvspan(0.0, 2.0, color=COL["BAND"], alpha=0.85, zorder=0)
    ax_a.axvline(2.0, color=COL["AMBER"], lw=0.7, ls="--", zorder=1)

    yticks_a, ylabels_a = [], []
    for y, (label, item, color, is_root, outcome) in zip(y_pos_a, rows_a):
        if item is None:
            ax_a.axhspan(y - 0.36, y + 0.36, color="#E9EEF2", alpha=0.85, zorder=1)
            ax_a.text(-5.7, y, label, fontsize=6.6, fontweight="bold", color=COL["INK"], va="center", ha="left", zorder=4)
            continue

        yticks_a.append(y)
        ylabels_a.append(label)
        w, w_lo, w_hi = item["d_rel"] * 100.0, item["lo"] * 100.0, item["hi"] * 100.0

        if label == "Tether-v2 vs Ridge":
            ax_a.axhspan(y - 0.44, y + 0.44, color=COL["BG_RED"], alpha=0.9, zorder=0)

        ax_a.errorbar(w, y + 0.14, xerr=[[w - w_lo], [w_hi - w]], fmt="o", color=color, ecolor=color, ms=4.0, elinewidth=1.1, capsize=1.8, zorder=5)
        if is_root and "lo_9833" in item:
            blo = item["lo_9833"] * 100.0
            ax_a.plot([blo, blo], [y + 0.01, y + 0.27], color=COL["INK"], lw=1.15, zorder=6)

        mse = item.get("mse")
        if mse and isinstance(mse.get("d_rel"), (int, float)):
            m, m_lo, m_hi = mse["d_rel"] * 100.0, mse["lo"] * 100.0, mse["hi"] * 100.0
            m_col = COL["AMBER"] if item.get("mse_sign_disagrees") else "#5C6873"
            ax_a.errorbar(m, y - 0.16, xerr=[[m - m_lo], [m_hi - m]], fmt="D", mfc="white", mec=m_col, ecolor=m_col, ms=3.3, elinewidth=0.95, capsize=1.5, zorder=4)

        v_col = COL["FAIL"] if outcome.startswith("Refuted") else (COL["MUTED"] if outcome == "Inconclusive" else COL["PASS"])
        ax_a.text(21.2, y, f"{w:+.2f}% {outcome}".replace("-", "−"), fontsize=6.2, fontweight="bold" if outcome != "Inconclusive" else "normal", color=v_col, va="center", ha="left", zorder=5)

    ax_a.set_yticks(yticks_a)
    ax_a.set_yticklabels(ylabels_a, fontsize=6.4)
    ax_a.set_xlim(-6.2, 34.0)
    ax_a.set_ylim(-0.65, n_rows_a - 0.35)
    ax_a.set_xticks([-5, 0, 5, 10, 15, 20])
    ax_a.grid(axis="x", color=COL["GRID"], lw=0.5, zorder=0)
    ax_a.set_xlabel("Relative loss reduction vs comparator (%)  [shaded: 2% margin]")
    ax_a.set_title("a   Pre-registered primary test families", loc="left", fontweight="bold", pad=6)

    # Panel b: Pre-registered secondary alternative shrinkage comparators
    ax_b = fig.add_subplot(gs[0, 1])
    i6 = app_c["item6_neutral_peers_89"]["contrasts"]

    peers_b = [
        ("Tether-v2 (primary)", conf["Family_V"]["root_vs_B1a"], COL["V"], False),
        ("CPOOL (primary)", conf["Family_P"]["root_vs_B1a"], COL["CPOOL"], False),
        ("CellularAI z-gate (+shared)", i6["CAI_full_zgated_plus_s__aW_vs_B1a"], COL["EXT"], False),
        ("EB-JS (+shared)", i6["EB_JS_plus_s__aW_vs_B1a"], COL["EXT"], False),
        ("EB-ash (+shared)", i6["EB_ash_plus_s__aW_vs_B1a"], COL["EXT"], False),
        ("RE-IVW (+shared)", i6["RE_IVW_shrink__aW_vs_B1a"], COL["EXT"], False),
        ("CellularAI full (+shared)", i6["CAI_full_plus_s__aW_vs_B1a"], COL["EXT"], False),
        ("Rhaister-O OLS (uncal.)", i6["Rhaister_OLS__a1_vs_B1a"], COL["V1"], False),
        ("Rhaister-O OLS (cal.)*", i6["Rhaister_OLS__aW_vs_B1a"], COL["AMBER"], True),
    ]

    y_pos_b = np.arange(len(peers_b))[::-1]
    ax_b.axvline(0.0, color="#64748b", lw=0.8, zorder=1)
    ax_b.axhline(len(peers_b) - 2.5, color="#A8B2BD", lw=0.7, ls=":", zorder=1)

    for y, (lbl, item, col, disagree) in zip(y_pos_b, peers_b):
        wobj = item["wmse_pb"] if "wmse_pb" in item else item
        mobj = item["mse"]
        w, w_lo, w_hi = wobj["d_rel"] * 100.0, wobj["lo"] * 100.0, wobj["hi"] * 100.0
        m, m_lo, m_hi = mobj["d_rel"] * 100.0, mobj["lo"] * 100.0, mobj["hi"] * 100.0
        if disagree:
            ax_b.axhspan(y - 0.42, y + 0.42, color=COL["BG_AMBER"], alpha=0.95, zorder=0)
        ax_b.errorbar(w, y + 0.14, xerr=[[w - w_lo], [w_hi - w]], fmt="o", color=col, ecolor=col, ms=3.6, elinewidth=1.05, capsize=1.5, zorder=5)
        m_col = COL["FAIL"] if disagree else "#5C6873"
        ax_b.errorbar(m, y - 0.15, xerr=[[m - m_lo], [m_hi - m]], fmt="D", mfc="white", mec=m_col, ecolor=m_col, ms=2.9, elinewidth=0.9, capsize=1.3, zorder=4)

    ax_b.set_yticks(y_pos_b)
    ax_b.set_yticklabels([p[0] for p in peers_b], fontsize=6.2)
    ax_b.set_xlim(-3.8, 17.8)
    ax_b.set_xticks([0, 5, 10, 15])
    ax_b.grid(axis="x", color=COL["GRID"], lw=0.5, zorder=0)
    ax_b.set_xlabel("Reduction vs MeanPool (%)")
    ax_b.set_title("b   Alternative shrinkage (secondary)", loc="left", fontweight="bold", pad=6)
    ax_b.text(17.3, 0.0, "Sign flip*", fontsize=5.8, color=COL["FAIL"], style="italic", va="center", ha="right")

    # Panel c: Conformal coverage + DE sign accuracy
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.62)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0])

    evals = app_4["row852_conformal_90pct"]["evaluations"]
    cov_items = [
        ("Tether-v2 WMSE", evals["V__wmse_pb"], COL["V"]),
        ("Tether-v1 WMSE", evals["A3__wmse_pb"], COL["V1"]),
        ("Tether-v2 MSE", evals["V__mse"], COL["AMBER"]),
        ("Tether-v1 MSE", evals["A3__mse"], COL["FAIL"]),
    ]
    y_c1 = np.arange(len(cov_items))[::-1]
    for y, (_, obj, col) in zip(y_c1, cov_items):
        val = obj["thp1_empirical_coverage"] * 100.0
        lo, hi = obj["thp1_coverage_ci95"][0] * 100.0, obj["thp1_coverage_ci95"][1] * 100.0
        ax_c1.barh(y, val, color=col, height=0.60, alpha=0.88, zorder=2)
        ax_c1.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="none", ecolor=COL["INK"], elinewidth=0.9, capsize=1.5, zorder=4)
        if val > 55.0:
            ax_c1.text(lo - 2.0, y, f"{val:.1f}%", fontsize=5.8, fontweight="bold", va="center", ha="right", color="white", zorder=5)
        else:
            ax_c1.text(hi + 1.8, y, f"{val:.1f}%", fontsize=5.9, va="center", ha="left", color=COL["INK"], zorder=5)
    ax_c1.axvline(83.33, color=COL["AMBER"], lw=0.9, ls="--", zorder=3)
    ax_c1.axvline(90.0, color=COL["INK"], lw=0.7, ls=":", zorder=3)
    ax_c1.set_yticks(y_c1)
    ax_c1.set_yticklabels([x[0] for x in cov_items], fontsize=6.0)
    ax_c1.set_xlim(0, 104)
    ax_c1.set_xticks([0, 25, 50, 75, 100])
    ax_c1.grid(axis="x", color=COL["GRID"], lw=0.5, zorder=0)
    ax_c1.set_xlabel("Empirical cov. (%) [5/6 ref. 83.3%, nom. 90%]", fontsize=6.1)
    ax_c1.set_title("c   Empirical coverage & DE sign", loc="left", fontweight="bold", pad=5)

    pa48 = app_5["5e_nmae_direction_reach90"]["per_arm_all48"]
    drf_w = app_5["5a_split_half_drf"]["all_evaluated_563"]["wmse_pb_vs_PM_B"]["median_drf"]
    de_items = [
        ("MeanPool", pa48["B1a"]["sign_acc_de_padj005"]["mean"] * 100.0, COL["CPOOL"]),
        ("Tether-v1", pa48["A3"]["sign_acc_de_padj005"]["mean"] * 100.0, COL["V1"]),
        ("CPOOL-15", pa48["CPOOL-15"]["sign_acc_de_padj005"]["mean"] * 100.0, COL["CPOOL15"]),
        ("Tether-v2", pa48["V"]["sign_acc_de_padj005"]["mean"] * 100.0, COL["V"]),
        ("Ridge", pa48["B2w"]["sign_acc_de_padj005"]["mean"] * 100.0, COL["RIDGE"]),
    ]
    y_c2 = np.arange(len(de_items))[::-1]
    ax_c2.barh(y_c2, [x[1] for x in de_items], color=[x[2] for x in de_items], height=0.60, alpha=0.88, zorder=2)
    ax_c2.axvline(50.0, color=COL["FAIL"], lw=0.9, ls="--", zorder=3)
    for y, (_, val, _) in zip(y_c2, de_items):
        ax_c2.text(val + 1.2, y, f"{val:.1f}%", fontsize=5.9, va="center", ha="left", color=COL["INK"])
    ax_c2.set_yticks(y_c2)
    ax_c2.set_yticklabels([x[0] for x in de_items], fontsize=6.0)
    ax_c2.set_xlim(0, 68)
    ax_c2.set_xticks([0, 25, 50])
    ax_c2.grid(axis="x", color=COL["GRID"], lw=0.5, zorder=0)
    drf_str = f"{drf_w:.3f}".replace("-", "−")
    ax_c2.set_xlabel(f"DE sign accuracy (%)  |  DRF = {drf_str}", fontsize=6.1)

    handles = [
        Line2D([0], [0], marker="o", color=COL["V"], lw=1.1, ms=4.0, label="WMSE-pb (primary in a; 95% CI)"),
        Line2D([0], [0], marker="D", mfc="white", mec="#5C6873", color="#5C6873", lw=0.9, ms=3.3, label="Plain MSE (secondary; 95% CI)"),
        Line2D([0], [0], marker="|", color=COL["INK"], lw=0, ms=6.0, mew=1.2, label="98.33% Bonferroni CI lower bound"),
        Line2D([0], [0], marker="D", mfc="white", mec=COL["AMBER"], color=COL["AMBER"], lw=0.9, ms=3.3, label="Metric sign disagreement*"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.045), columnspacing=1.2, handletextpad=0.5)
    fig.text(
        0.5, 0.008,
        "*Opposite signs between WMSE-pb and plain MSE (Tether-v2 vs Ridge: −3.81% vs +18.88%; Rhaister-O OLS cal.: +8.62% vs −1.42%): no uniform gain across genes.",
        ha="center", va="bottom", fontsize=5.9, color=COL["MUTED"], style="italic",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        out = OUT_DIR / f"figure_thp1.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"Wrote {OUT_DIR}/figure_thp1.{{svg,pdf,png}} (verified 4/4 SHA-256 digests)")


if __name__ == "__main__":
    main()
