#!/usr/bin/env python3
"""Render publication-grade PUB-E03-THP1 blind 10x CRISPRi figure (3 panels, 178 x 142 mm, >= 7 pt).

Strict provenance & isolation:
  - Reads ONLY the four SHA-256-pinned JSON result files under
    `data/thp1_step6_results/`.
  - Standalone public figure script reading only local SHA-256-verified summary JSONs.
  - Typography >= 7.0 pt DejaVu Sans at 178 mm double-column width; harmonized
    colorblind-safe palette from `figures/code/plot_bioinfo_4fig.py`.
  - Respects every PUB-E03-THP1 reporting invariant:
      * Confirmatory Families P (CPOOL), A3 (Tether-v1), and V (Tether-v2)
        are visually separated and never combined into one verdict.
      * Every plain-MSE companion and Appendix A diagnostic is explicitly
        labelled exploratory.
      * Metric-sign disagreements (T2-V, Rhaister_OLS aW) are explicitly
        marked with no uniform-gain claim.
      * Neutral peer variants carrying Tether's shared shrinkage carry
        `(+Tether shared part)` in caption / `(+shared)` shorthand on tick.

Outputs:
  - `figures/out/figure_thp1.{svg,pdf,png}`
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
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

FS = 7.0
FS_SUB = 7.4

COL = {
    "V": "#0d47a1",        # deep navy (Tether-v2)
    "A3": "#00838f",       # teal (Tether-v1)
    "CPOOL": "#455a64",    # slate (CPOOL)
    "B1a": "#78909c",      # muted steel
    "B2w": "#6a1b9a",      # purple
    "EXT": "#d84315",      # burnt orange (neutral peers)
    "AMBER": "#e65100",    # warm amber (warning / disagreement)
    "PASS": "#2e7d32",     # green
    "FAIL": "#c62828",     # crimson red
    "INK": "#1a202c",
    "MUTED": "#4a5568",
    "GRID": "#e2e8f0",
    "BG_RED": "#fef2f2",
    "BG_AMBER": "#fffbeb",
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
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": FS,
        "axes.titlesize": FS_SUB,
        "axes.labelsize": FS,
        "xtick.labelsize": FS,
        "ytick.labelsize": FS,
        "legend.fontsize": 6.6,
        "axes.edgecolor": "#94a3b8",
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

    # Top title banner (clean 2-line wrap, zero edge clipping)
    n_t = res["n_evaluated"]
    med_g = int(round(res["G_size_median"]))
    med_neff = res["n_eff_median"]
    fig.suptitle(
        f"Blind 10x CRISPRi evaluation on stimulated THP-1 macrophages (PUB-E03-THP1)\n"
        f"n = {n_t} targets  |  median |G(t)| = {med_g:,}  |  median n_eff = {med_neff:,.1f}  |  dual parity = 0.0",
        fontsize=7.6,
        fontweight="bold",
        color=COL["INK"],
        x=0.5,
        y=0.982,
        linespacing=1.35,
    )

    # Generous inter-column gutter so Panel a verdict column never approaches Panel b y-ticks
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[1.10, 0.90],
        height_ratios=[1.05, 0.95],
        wspace=0.58,
        hspace=0.45,
        left=0.145,
        right=0.980,
        top=0.890,
        bottom=0.145,
    )

    # ------------------------------------------------------------------
    # Panel a (left column, spanning both rows): Three separate confirmatory families
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[:, 0])
    conf = res["confirmatory"]

    rows_a = [
        ("Family P (CPOOL) — Table A Row 2", None, None, None, None),
        ("T1-P: CPOOL vs B1a", conf["Family_P"]["root_vs_B1a"], COL["CPOOL"], True, "Supported"),
        ("CPOOL vs PM", conf["Family_P"]["companion_vs_PM"], COL["CPOOL"], False, "Inconclusive"),
        ("CPOOL vs B0", conf["Family_P"]["companion_vs_B0"], COL["CPOOL"], False, "Supported"),
        ("Family A3 (Tether-v1) — Table A Row 2", None, None, None, None),
        ("T1-A3: A3 vs B1a", conf["Family_A3"]["root_vs_B1a"], COL["A3"], True, "Supported"),
        ("A3 vs PM", conf["Family_A3"]["companion_vs_PM"], COL["A3"], False, "Inconclusive"),
        ("A3 vs B0", conf["Family_A3"]["companion_vs_B0"], COL["A3"], False, "Supported"),
        ("Family V (Tether-v2) — Table A Row 1", None, None, None, None),
        ("T1-V: V vs B1a", conf["Family_V"]["root_vs_B1a"], COL["V"], True, "Supported"),
        ("V vs PM", conf["Family_V"]["companion_vs_PM"], COL["V"], False, "Supported"),
        ("V vs B0", conf["Family_V"]["companion_vs_B0"], COL["V"], False, "Supported"),
        ("T3-V: V vs A3 (m=0)", conf["Family_V"]["T3-V"], COL["V"], False, "Supported"),
        ("T2-V: V vs B2w", conf["Family_V"]["T2-V"], COL["FAIL"], False, "Refuted*"),
    ]

    n_rows_a = len(rows_a)
    y_pos_a = np.arange(n_rows_a)[::-1]

    # Reference lines & practical margin band (+2% for T1 vs B1a)
    ax_a.axvline(0.0, color="#64748b", lw=0.8, ls="-", zorder=1)
    ax_a.axvspan(0.0, 2.0, color="#eef2f6", alpha=0.9, zorder=0)
    ax_a.axvline(2.0, color="#94a3b8", lw=0.7, ls="--", zorder=1)

    yticks_a = []
    ylabels_a = []
    for y, (label, item, color, is_root, verdict) in zip(y_pos_a, rows_a):
        if item is None:
            ax_a.axhspan(y - 0.36, y + 0.36, color="#e2e8f0", alpha=0.65, zorder=1)
            ax_a.text(
                -5.7, y, label,
                fontsize=6.7, fontweight="bold", color=COL["INK"],
                va="center", ha="left", zorder=4,
            )
            continue

        yticks_a.append(y)
        ylabels_a.append(label)

        w = item["d_rel"] * 100.0
        w_lo = item["lo"] * 100.0
        w_hi = item["hi"] * 100.0

        if label.startswith("T2-V"):
            ax_a.axhspan(y - 0.44, y + 0.44, color=COL["BG_RED"], alpha=0.9, zorder=0)

        # Confirmatory WMSE-pb point + 95% CI
        ax_a.errorbar(
            w, y + 0.14,
            xerr=[[w - w_lo], [w_hi - w]],
            fmt="o", color=color, ecolor=color,
            ms=4.1, elinewidth=1.15, capsize=1.8, zorder=5,
        )
        # 98.33% Bonferroni lower tick on T1 root tests
        if is_root and "lo_9833" in item:
            blo = item["lo_9833"] * 100.0
            ax_a.plot([blo, blo], [y + 0.01, y + 0.27], color=COL["INK"], lw=1.15, zorder=6)

        # Exploratory Plain MSE companion
        mse = item.get("mse")
        if mse and isinstance(mse.get("d_rel"), (int, float)):
            m = mse["d_rel"] * 100.0
            m_lo = mse["lo"] * 100.0
            m_hi = mse["hi"] * 100.0
            m_col = COL["AMBER"] if item.get("mse_sign_disagrees") else "#475569"
            ax_a.errorbar(
                m, y - 0.16,
                xerr=[[m - m_lo], [m_hi - m]],
                fmt="D", mfc="white", mec=m_col, ecolor=m_col,
                ms=3.4, elinewidth=0.95, capsize=1.5, zorder=4,
            )

        # Verdict text cleanly inside Panel a right margin (no spill outside xlim!)
        v_col = (
            COL["FAIL"] if verdict.startswith("Refuted")
            else (COL["MUTED"] if verdict == "Inconclusive" else COL["PASS"])
        )
        ax_a.text(
            21.2, y,
            f"{w:+.2f}% {verdict}",
            fontsize=6.3, fontweight="bold" if verdict != "Inconclusive" else "normal",
            color=v_col, va="center", ha="left", zorder=5,
        )

    ax_a.set_yticks(yticks_a)
    ax_a.set_yticklabels(ylabels_a, fontsize=6.5)
    ax_a.set_xlim(-6.2, 33.8)
    ax_a.set_ylim(-0.65, n_rows_a - 0.35)
    ax_a.set_xticks([-5, 0, 5, 10, 15, 20])
    ax_a.grid(axis="x", color=COL["GRID"], lw=0.5, zorder=0)
    ax_a.set_xlabel("Relative loss reduction vs comparator (%)  [shaded: +2% T1 margin]")
    ax_a.set_title("a   Confirmatory families (separate; never combined)", loc="left", fontweight="bold", pad=6)

    # ------------------------------------------------------------------
    # Panel b (top-right): Neutral Shrinkage Peers (Item 6, Exploratory)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    i6 = app_c["item6_neutral_peers_89"]["contrasts"]

    peers_b = [
        ("V (conf. WMSE)", conf["Family_V"]["root_vs_B1a"], COL["V"], False),
        ("CPOOL (conf. WMSE)", conf["Family_P"]["root_vs_B1a"], COL["CPOOL"], False),
        ("CAI_zgated (+shared)", i6["CAI_full_zgated_plus_s__aW_vs_B1a"], COL["EXT"], False),
        ("EB_JS (+shared)", i6["EB_JS_plus_s__aW_vs_B1a"], COL["EXT"], False),
        ("EB_ash (+shared)", i6["EB_ash_plus_s__aW_vs_B1a"], COL["EXT"], False),
        ("RE_IVW (+shared)", i6["RE_IVW_shrink__aW_vs_B1a"], COL["EXT"], False),
        ("CAI_full (+shared)", i6["CAI_full_plus_s__aW_vs_B1a"], COL["EXT"], False),
        ("Rhaister_OLS (a1)", i6["Rhaister_OLS__a1_vs_B1a"], "#0f766e", False),
        ("Rhaister_OLS (aW)*", i6["Rhaister_OLS__aW_vs_B1a"], COL["AMBER"], True),
    ]

    y_pos_b = np.arange(len(peers_b))[::-1]
    ax_b.axvline(0.0, color="#64748b", lw=0.8, zorder=1)
    ax_b.axhline(len(peers_b) - 2.5, color="#94a3b8", lw=0.7, ls=":", zorder=1)

    for y, (lbl, item, col, disagree) in zip(y_pos_b, peers_b):
        wobj = item["wmse_pb"] if "wmse_pb" in item else item
        mobj = item["mse"]
        w, w_lo, w_hi = wobj["d_rel"] * 100.0, wobj["lo"] * 100.0, wobj["hi"] * 100.0
        m, m_lo, m_hi = mobj["d_rel"] * 100.0, mobj["lo"] * 100.0, mobj["hi"] * 100.0

        if disagree:
            ax_b.axhspan(y - 0.42, y + 0.42, color=COL["BG_AMBER"], alpha=0.95, zorder=0)

        ax_b.errorbar(
            w, y + 0.14, xerr=[[w - w_lo], [w_hi - w]],
            fmt="o", color=col, ecolor=col, ms=3.7, elinewidth=1.05, capsize=1.5, zorder=5,
        )
        m_col = COL["FAIL"] if disagree else "#475569"
        ax_b.errorbar(
            m, y - 0.15, xerr=[[m - m_lo], [m_hi - m]],
            fmt="D", mfc="white", mec=m_col, ecolor=m_col, ms=3.0, elinewidth=0.9, capsize=1.3, zorder=4,
        )

    ax_b.set_yticks(y_pos_b)
    ax_b.set_yticklabels([p[0] for p in peers_b], fontsize=6.3)
    ax_b.set_xlim(-3.8, 17.8)
    ax_b.set_xticks([0, 5, 10, 15])
    ax_b.grid(axis="x", color=COL["GRID"], lw=0.5, zorder=0)
    ax_b.set_xlabel("Reduction vs B1a (%)")
    ax_b.set_title("b   Item 6 neutral peers (exploratory)", loc="left", fontweight="bold", pad=6)
    ax_b.text(
        17.3, 0.0, "Out:\nsign flip*",
        fontsize=5.8, color=COL["FAIL"], style="italic", va="center", ha="right",
    )

    # ------------------------------------------------------------------
    # Panel c (bottom-right): Split into c1 (Conformal) and c2 (DE Sign Accuracy)
    # ------------------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.68, height_ratios=[1.05, 0.95])
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0])

    # c1: Cross-study split-conformal coverage vs 83.3% finite-sample cap & 90% nominal
    evals = app_4["row852_conformal_90pct"]["evaluations"]
    conf_bars = [
        ("A3 WMSE-pb", evals["A3__wmse_pb"], COL["A3"]),
        ("V WMSE-pb", evals["V__wmse_pb"], COL["V"]),
        ("V MSE", evals["V__mse"], "#64748b"),
        ("A3 MSE", evals["A3__mse"], "#94a3b8"),
    ]
    y_c1 = np.arange(len(conf_bars))[::-1]
    cap_pct = evals["A3__wmse_pb"]["finite_sample_study_exchangeable_cap"] * 100.0  # 83.33%

    ax_c1.axvline(cap_pct, color=COL["AMBER"], lw=1.0, ls="--", zorder=3)
    ax_c1.axvline(90.0, color=COL["FAIL"], lw=0.9, ls=":", zorder=3)
    for y, (lbl, ev, col) in zip(y_c1, conf_bars):
        cov = ev["thp1_empirical_coverage"] * 100.0
        lo, hi = ev["thp1_coverage_ci95"][0] * 100.0, ev["thp1_coverage_ci95"][1] * 100.0
        ax_c1.barh(y, cov, height=0.60, color=col, alpha=0.86, zorder=2)
        ax_c1.errorbar(cov, y, xerr=[[cov - lo], [hi - cov]], fmt="none", ecolor=COL["INK"], elinewidth=0.85, capsize=1.4, zorder=4)
        # Put label neatly inside/outside so 74.6% doesn't collide with 83.3% dashed line
        if cov > 65:
            ax_c1.text(lo - 2.0, y, f"{cov:.1f}%", fontsize=6.1, fontweight="bold", va="center", ha="right", color="white", zorder=5)
        else:
            ax_c1.text(hi + 1.8, y, f"{cov:.1f}%", fontsize=6.2, va="center", ha="left", color=COL["INK"], zorder=5)

    ax_c1.set_yticks(y_c1)
    ax_c1.set_yticklabels([b[0] for b in conf_bars], fontsize=6.2)
    ax_c1.set_xlim(0, 102)
    ax_c1.set_xticks([0, 25, 50, 75, 100])
    ax_c1.grid(axis="x", color=COL["GRID"], lw=0.5, zorder=0)
    ax_c1.set_xlabel("Conformal cov. (%) [cap 83.3%, nom. 90%]")
    ax_c1.set_title("c   Transfer boundaries (exploratory)", loc="left", fontweight="bold", pad=5)

    # c2: DE gene sign accuracy (p_adj < 0.05, n = 181 targets) vs 50% chance
    pa48 = app_5["5e_nmae_direction_reach90"]["per_arm_all48"]
    sign_arms = [
        ("B1a", pa48["B1a"]["sign_acc_de_padj005"]["mean"] * 100.0, COL["B1a"]),
        ("A3", pa48["A3"]["sign_acc_de_padj005"]["mean"] * 100.0, COL["A3"]),
        ("CPOOL", pa48["CPOOL"]["sign_acc_de_padj005"]["mean"] * 100.0, COL["CPOOL"]),
        ("V", pa48["V"]["sign_acc_de_padj005"]["mean"] * 100.0, COL["V"]),
        ("B2w", pa48["B2w"]["sign_acc_de_padj005"]["mean"] * 100.0, COL["B2w"]),
    ]
    x_c2 = np.arange(len(sign_arms))
    ax_c2.axhline(50.0, color=COL["FAIL"], lw=0.9, ls="--", zorder=3)
    ax_c2.text(4.42, 52.5, "50% chance", fontsize=6.0, color=COL["FAIL"], ha="right", va="bottom")
    for x, (lbl, val, col) in zip(x_c2, sign_arms):
        ax_c2.bar(x, val, width=0.56, color=col, alpha=0.88, zorder=2)
        ax_c2.text(x, val + 2.8, f"{val:.1f}%", fontsize=6.1, ha="center", va="bottom", color=COL["INK"])

    ax_c2.set_xticks(x_c2)
    ax_c2.set_xticklabels([s[0] for s in sign_arms], fontsize=6.4)
    ax_c2.set_ylim(0, 75)
    ax_c2.set_yticks([0, 25, 50])
    ax_c2.grid(axis="y", color=COL["GRID"], lw=0.5, zorder=0)
    ax_c2.set_ylabel("DE sign (%)")
    drf_w = app_5["5a_split_half_drf"]["all_evaluated_563"]["wmse_pb_vs_PM_B"]["median_drf"]
    ax_c2.set_xlabel(f"DE genes (n = 181)  |  Split-half DRF = {drf_w:.3f}")

    # Dedicated clean figure-level legend + footnote strip at bottom (zero overlap with data!)
    leg_handles = [
        Line2D([0], [0], marker="o", color=COL["V"], lw=1.1, ms=4.0, label="WMSE-pb (confirmatory in a; 95% CI)"),
        Line2D([0], [0], marker="|", color=COL["INK"], lw=0, ms=6.0, mew=1.2, label="98.33% Bonf. lower (T1)"),
        Line2D([0], [0], marker="D", mfc="white", mec="#475569", color="#475569", lw=0.9, ms=3.4, label="Plain MSE (exploratory)"),
        Line2D([0], [0], marker="D", mfc="white", mec=COL["AMBER"], color=COL["AMBER"], lw=0.9, ms=3.4, label="Plain MSE (sign disagrees*)"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.048),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=6.2,
        columnspacing=0.9,
        handletextpad=0.4,
        borderpad=0.35,
    )
    fig.text(
        0.50, 0.006,
        "*Metric disagreement (T2-V: −3.81% WMSE-pb vs +18.88% plain MSE; Rhaister_OLS aW: +8.62% vs −1.42%):\n"
        "no uniform gain across measured genes. (+shared) = (+Tether shared part). Panel c shows D-4 (top) and D-7 (bottom).",
        fontsize=5.8,
        color=COL["MUTED"],
        style="italic",
        ha="center",
        va="bottom",
        linespacing=1.25,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        out_p = OUT_DIR / f"figure_thp1.{ext}"
        fig.savefig(out_p, dpi=300)
        print(f"Wrote {out_p} ({out_p.stat().st_size:,} B)")
    plt.close(fig)


if __name__ == "__main__":
    main()
