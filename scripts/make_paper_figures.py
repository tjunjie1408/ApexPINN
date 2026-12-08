"""Generate NeurIPS vector PDF and 300 dpi PNG figures under paper/figures/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.ticker import NullFormatter, NullLocator, ScalarFormatter

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.eval.paper_artifacts import collect_paper_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "blue_main": "#355F76",
    "blue_soft": "#6E8897",
    "green_main": "#58776A",
    "red_main": "#986053",
    "gray_dark": "#41494D",
    "gray_mid": "#737B80",
    "amber": "#92713E",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "apexpinn-paper-figures-v1",
        }
    )


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> dict[str, str]:
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None})
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.04, metadata={"Date": None})
    plt.close(fig)
    return {
        "pdf": digest(pdf_path),
        "png": digest(png_path),
        "svg": digest(svg_path),
    }


def plot_fig1_s1_and_g1(metrics: dict, out_dir: Path) -> dict[str, str]:
    """Plot synthetic S1 parameter recovery vs real G1 multi-horizon error."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.55))

    # Panel A: Synthetic S1b seed0 absolute relative parameter error (O6 subset)
    params = ["rho_c[C2]", "rho_c[C3]", "rho_c[C4]", "k_c[C2]", "k_c[C3]", "k_c[C4]"]
    labels = [r"$\rho_{C2}$", r"$\rho_{C3}$", r"$\rho_{C4}$", r"$k_{C2}$", r"$k_{C3}$", r"$k_{C4}$"]
    m1_pct = [abs(metrics["s1"]["m1_seed0_rel_error"][p]) * 100.0 for p in params]
    m2_pct = [abs(metrics["s1"]["m2_seed0_rel_error"][p]) * 100.0 for p in params]

    x = np.arange(len(params))
    w = 0.36
    ax1.bar(x - w / 2, m1_pct, width=w, color=PALETTE["red_main"], label="M1 collocation")
    ax1.bar(x + w / 2, m2_pct, width=w, color=PALETTE["blue_main"], label="M2 Diffrax ODE")
    ax1.plot(
        [-0.45, 2.45],
        [15.0, 15.0],
        color=PALETTE["gray_dark"],
        linestyle="--",
        linewidth=0.95,
        label=r"$\rho$ tol. (15%)",
        zorder=4,
    )
    ax1.plot(
        [2.55, 5.45],
        [25.0, 25.0],
        color=PALETTE["amber"],
        linestyle="-.",
        linewidth=0.95,
        label=r"$k$ tol. (25%)",
        zorder=4,
    )
    ax1.set_yscale("log")
    ax1.set_ylim(0.08, 6500.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("|Relative error| (%, log)")
    ax1.set_title("(a) Synthetic recovery (0.05 s, seed 0)")
    ax1.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax1.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.6, columnspacing=0.8, handlelength=1.4)

    # Panel B: Real G1 phi_mid forecast RMSE across horizons
    horizons = [1, 3, 5, 10]
    g1_scores = metrics["g1_mid"]["scores"]
    for model, color, marker in (
        ("B0", PALETTE["gray_dark"], "o"),
        ("B3", PALETTE["blue_main"], "s"),
        ("B1", PALETTE["green_main"], "^"),
        ("B2", PALETTE["red_main"], "D"),
    ):
        ys = [float(g1_scores[model][str(h)]["rmse"]) for h in horizons]
        ax2.plot(horizons, ys, color=color, marker=marker, markersize=4.0, linewidth=1.4, label=model)

    ax2.set_yscale("log")
    ax2.set_ylim(0.68, 9.8)
    ax2.set_yticks([0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0])
    y_fmt = ScalarFormatter()
    y_fmt.set_scientific(False)
    ax2.yaxis.set_major_formatter(y_fmt)
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax2.set_xticks(horizons)
    ax2.set_xlabel("Forecast horizon H (laps)")
    ax2.set_ylabel("Pooled 6-fold RMSE (s, log)")
    ax2.set_title(r"(b) Development baselines ($\phi_{\mathrm{mid}}$, 40 events)")
    ax2.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax2.legend(frameon=False, loc="upper left", ncol=2)

    ax_ins = ax2.inset_axes([0.55, 0.33, 0.43, 0.27])
    for model, color, marker in (
        ("B0", PALETTE["gray_dark"], "o"),
        ("B3", PALETTE["blue_main"], "s"),
        ("B1", PALETTE["green_main"], "^"),
    ):
        ys = [float(g1_scores[model][str(h)]["rmse"]) for h in horizons]
        ax_ins.plot(horizons, ys, color=color, marker=marker, markersize=2.8, linewidth=1.15)
    ax_ins.set_facecolor("white")
    ax_ins.set_xlim(0.4, 10.6)
    ax_ins.set_ylim(0.72, 1.35)
    ax_ins.set_xticks(horizons)
    ax_ins.set_yticks([0.8, 1.0, 1.2])
    ax_ins.tick_params(labelsize=5.8, length=2.0, pad=1.2)
    ax_ins.set_title("Linear zoom: B0, B3, B1", fontsize=5.8, pad=1.8)
    ax_ins.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax_ins.spines["top"].set_visible(False)
    ax_ins.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.8)
    return _save_dual(fig, out_dir, "fig1_s1_identifiability")


def plot_fig2_route_a_strategy(metrics: dict, out_dir: Path) -> dict[str, str]:
    """Plot Route A zero-fit HARD usage restoration and H4 rank stability."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.55))

    arms = metrics["route_a"]["arms"]
    obs_maj_hard_pct = (
        float(
            metrics["posthoc_diagnostics"]["observed_hard_usage"]["dev_primary_29"][
                "majority_hard_races_rate"
            ]
        )
        * 100.0
    )
    arm_keys = [
        ("global_m2_v1_db_0.3_mean", "M2\n(db=0.3)", PALETTE["red_main"]),
        ("global_m2_emp_pava_mean", "M2 emp.\n+PAVA", PALETTE["blue_main"]),
        ("global_m2_emp_pava_p90", "M2 emp.\nPAVA p90", PALETTE["green_main"]),
        ("global_b0_emp_pava_mean", "B0 emp.\n+PAVA\n(N=28)", PALETTE["gray_mid"]),
    ]
    xs = np.arange(len(arm_keys))
    hard_pct = [float(arms[k]["hard_usage_rate"]) * 100.0 for k, _, _ in arm_keys]
    colors = [c for _, _, c in arm_keys]
    bars = ax1.bar(xs, hard_pct, width=0.56, color=colors, zorder=3)
    ax1.axhline(
        obs_maj_hard_pct,
        color=PALETTE["gray_dark"],
        linestyle="--",
        linewidth=0.95,
        label=f"Obs. maj. HARD: {obs_maj_hard_pct:.1f}%",
        zorder=2,
    )
    for bar, val in zip(bars, hard_pct, strict=True):
        label_y = obs_maj_hard_pct + 2.2 if 0 <= obs_maj_hard_pct - val < 10 else val + 2.2
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            label_y,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.0,
            bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=6,
        )
    ax1.set_ylim(0.0, 120.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl, _ in arm_keys])
    ax1.set_ylabel("HARD tire recommended (%)")
    ax1.set_title("(a) HARD compound restoration (N=29)")
    ax1.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.4, handlelength=1.8)

    h4 = metrics["route_a"]["h4"]
    h4_specs = [
        ("Det. single\nM2", h4["global_boot_m2_single1_point"], PALETTE["red_main"]),
        ("Ens-5 M2\nmean boot.", h4["global_boot_m2_ens5_mean"], PALETTE["blue_main"]),
        ("Ens-5 M2\np90 boot.", h4["global_boot_m2_ens5_p90"], PALETTE["green_main"]),
        ("Ens-5 M2\npit shift", h4["global_pit_shift_m2_ens_mean"], PALETTE["gray_dark"]),
    ]
    x2 = np.arange(len(h4_specs))
    means = [float(row["mean_tau"]) for _, row, _ in h4_specs]
    mins = [float(row["min_tau"]) for _, row, _ in h4_specs]
    c2 = [c for _, _, c in h4_specs]
    ax2.bar(x2, means, width=0.55, color=c2, alpha=0.9)
    min_sc = ax2.scatter(
        x2,
        mins,
        color=PALETTE["amber"],
        edgecolor="black",
        linewidth=0.5,
        zorder=5,
        s=26,
        label=r"Min $\tau_K$",
    )
    for idx, m_val in enumerate(means):
        ax2.text(idx, m_val + 0.015, f"{m_val:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax2.set_ylim(0.0, 1.24)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _, _ in h4_specs])
    ax2.set_ylabel(r"Kendall rank correlation $\tau_K$")
    ax2.set_title("(b) Strategy rank stability (N=29)")
    ax2.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    p_mean = Patch(facecolor="#9CA3AF", edgecolor="none", label=r"Mean $\tau_K$")
    ax2.legend(handles=[p_mean, min_sc], frameon=False, loc="upper left", ncol=2, columnspacing=0.8)

    fig.tight_layout(pad=0.8)
    return _save_dual(fig, out_dir, "fig2_strategy_route_a")


def plot_fig3_stage2_loco_pooled(metrics: dict, out_dir: Path) -> dict[str, str]:
    """Plot Stage 2 per-fold & pooled H=5 RMSE reductions and pooled strategy trade-offs."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.95))

    st2 = metrics["stage2_pooled"]
    s2c = metrics["posthoc_diagnostics"]["stage2_circuit_bootstrap"]
    ex_f4 = s2c["ex_f4"]
    pooled_c = s2c["pooled_6fold"]
    ra_h4 = metrics["route_a"]["h4"]["global_boot_m2_ens5_mean"]
    if int(metrics["route_a"]["primary_events"]) != int(st2["n_primary_events"]):
        raise ValueError("Route A and Stage 2 primary event counts must match for panel (b)")
    per_fold = st2["per_fold"]

    ex_m2 = ex_f4["vs_M2_v1"]
    pl_m2 = pooled_c["vs_M2_v1"]
    ex_b0 = ex_f4["vs_B0"]
    pl_b0 = pooled_c["vs_B0"]

    labels = [row["fold"] for row in per_fold] + ["Ex-F4\n(5)", "Pooled\n(6)"]
    m2_est = [float(row["h5_vs_m2_v1"]["rel_rmse_reduction"]) * 100.0 for row in per_fold] + [
        float(ex_m2["rel_rmse_reduction"]) * 100.0,
        float(pl_m2["rel_rmse_reduction"]) * 100.0,
    ]
    m2_lo = [float(row["h5_vs_m2_v1"]["ci95_low"]) * 100.0 for row in per_fold] + [
        float(ex_m2["circuit_then_stint"]["ci95_low"]) * 100.0,
        float(pl_m2["circuit_then_stint"]["ci95_low"]) * 100.0,
    ]
    m2_hi = [float(row["h5_vs_m2_v1"]["ci95_high"]) * 100.0 for row in per_fold] + [
        float(ex_m2["circuit_then_stint"]["ci95_high"]) * 100.0,
        float(pl_m2["circuit_then_stint"]["ci95_high"]) * 100.0,
    ]
    b0_est = [float(row["h5_vs_b0"]["rel_rmse_reduction"]) * 100.0 for row in per_fold] + [
        float(ex_b0["rel_rmse_reduction"]) * 100.0,
        float(pl_b0["rel_rmse_reduction"]) * 100.0,
    ]
    is_high_lr = [float(row["learning_rate"]) >= 0.01 for row in per_fold] + [False, False]
    is_summary = [False] * len(per_fold) + [True, True]

    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.25, 7.65])
    ax1.axvspan(3.55, 5.45, color="#FBEAEA", alpha=0.65, zorder=0, label="High-LR (0.1) collapse")
    ax1.axvline(5.6, color=PALETTE["gray_mid"], linestyle=":", linewidth=0.85, zorder=1)
    ax1.axhline(0.0, color=PALETTE["gray_dark"], linestyle="-", linewidth=0.75, zorder=1)
    ax1.axhline(-2.0, color=PALETTE["amber"], linestyle="--", linewidth=0.85, zorder=1, label="Gate -2%")

    for idx in range(len(labels)):
        err = [[max(0.0, m2_est[idx] - m2_lo[idx])], [max(0.0, m2_hi[idx] - m2_est[idx])]]
        if is_summary[idx]:
            color = PALETTE["green_main"]
            marker = "D"
            lbl = "Summary (circuit CI)" if idx == len(per_fold) else None
        elif is_high_lr[idx]:
            color = PALETTE["red_main"]
            marker = "s"
            lbl = "Fold LR=0.1 (race CI)" if idx == 4 else None
        else:
            color = PALETTE["blue_main"]
            marker = "o"
            lbl = "Fold low-LR (race CI)" if idx == 0 else None
        ax1.errorbar(
            x[idx] - 0.13,
            m2_est[idx],
            yerr=err,
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.0,
            capsize=2.3,
            markersize=4.0,
            zorder=4,
            label=lbl,
        )
    ax1.scatter(
        x + 0.14,
        b0_est,
        marker="^",
        s=24,
        color=PALETTE["gray_dark"],
        zorder=4,
        label="vs B0 (point est.)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=5.8)
    ax1.set_xlim(-0.6, 8.3)
    ax1.set_ylim(-29.0, 27.5)
    ax1.set_ylabel("H=5 RMSE reduction (%)")
    ax1.set_title("(a) Hier. M2 H=5 parity: folds vs summaries", pad=34)
    ax1.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax1.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.48, 1.01),
        fontsize=5.2,
        ncol=2,
        columnspacing=0.55,
        handletextpad=0.3,
    )

    arms = [
        ("M2\n(db=0.3)", st2["v1_mean"], st2["h4_v1"]["global_boot_m2_ens5_mean"], PALETTE["red_main"]),
        ("M2 emp.\n+PAVA", st2["pava_mean"], ra_h4, PALETTE["green_main"]),
        ("Hier. M2\nraw", st2["raw_mean"], st2["h4_raw"]["global_boot_m2_ens5_mean"], PALETTE["blue_main"]),
    ]
    bar_x = np.arange(len(arms), dtype=float) - 0.17
    hard_vals = [float(a["hard_usage_rate"]) * 100.0 for _, a, _, _ in arms]
    bars = ax2.bar(bar_x, hard_vals, width=0.34, color=[c for _, _, _, c in arms])
    for bar, val in zip(bars, hard_vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.5,
        )
    ax2.set_ylim(0.0, 114.0)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xticks(np.arange(len(arms)))
    ax2.set_xticklabels([lbl for lbl, _, _, _ in arms])
    ax2.set_ylabel("HARD compound usage (%)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    tau_x = np.arange(len(arms), dtype=float) + 0.18
    tau_means = [float(h4_row["mean_tau"]) for _, _, h4_row, _ in arms]
    tau_mins = [float(h4_row["min_tau"]) for _, _, h4_row, _ in arms]
    ax2_r.scatter(
        tau_x,
        tau_means,
        color=PALETTE["gray_dark"],
        marker="o",
        s=32,
        zorder=5,
        label=r"Boot mean $\tau_K$",
    )
    ax2_r.scatter(
        tau_x,
        tau_mins,
        color=PALETTE["amber"],
        edgecolor="black",
        linewidth=0.5,
        marker="v",
        s=28,
        zorder=5,
        label=r"Boot min $\tau_K$",
    )
    ax2_r.set_ylim(0.55, 1.08)
    ax2_r.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax2_r.tick_params(axis="y", direction="in", length=3)
    ax2_r.set_ylabel(r"Kendall $\tau_K$")
    ax2.set_title("(b) Pooled 6-fold strategy (N=29)", pad=34)
    ax2.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    p_hard = Patch(facecolor="#9CA3AF", edgecolor="none", label="HARD (%)")
    h_r, l_r = ax2_r.get_legend_handles_labels()
    ax2.legend(
        [p_hard, *h_r],
        ["HARD (%)", *l_r],
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        fontsize=5.6,
        ncol=2,
        columnspacing=0.6,
        handletextpad=0.35,
    )

    fig.subplots_adjust(left=0.10, right=0.90, top=0.76, bottom=0.14, wspace=0.40)
    return _save_dual(fig, out_dir, "fig3_stage2_loco_pooled")


def plot_fig4_route_a_factorial(metrics: dict, out_dir: Path) -> dict[str, str]:
    """Plot same-cohort Route A 2x2 factorial (offset x PAVA) HARD rate vs first-stop gap."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.75))

    arms = metrics["route_a"]["arms"]
    obs_maj_hard_pct = (
        float(
            metrics["posthoc_diagnostics"]["observed_hard_usage"]["dev_primary_29"][
                "majority_hard_races_rate"
            ]
        )
        * 100.0
    )
    n_primary = int(metrics["route_a"]["primary_events"])
    raw_keys = ("global_m2_v1_db_0.3_mean", "global_m2_emp_unproj_mean")
    pava_keys = ("global_m2_pava_db_0.30_mean", "global_m2_emp_pava_mean")
    x_labels = ["Assumed offset\n($\\Delta b = 0.3$ s)", "Empirical\noffsets"]

    x = np.arange(len(x_labels))
    width = 0.34

    raw_hard = [float(arms[k]["hard_usage_rate"]) * 100.0 for k in raw_keys]
    pava_hard = [float(arms[k]["hard_usage_rate"]) * 100.0 for k in pava_keys]
    raw_gap = [float(arms[k]["gap_mean_laps"]) for k in raw_keys]
    pava_gap = [float(arms[k]["gap_mean_laps"]) for k in pava_keys]
    raw_med = [float(arms[k]["gap_median_laps"]) for k in raw_keys]
    pava_med = [float(arms[k]["gap_median_laps"]) for k in pava_keys]
    stop_match_pct = float(arms[pava_keys[1]]["modal_stop_agreement_rate"]) * 100.0

    b1_raw = ax1.bar(
        x - width / 2,
        raw_hard,
        width=width,
        color=PALETTE["blue_soft"],
        edgecolor="black",
        linewidth=0.8,
        zorder=3,
        label="Raw (bars)",
    )
    b1_pava = ax1.bar(
        x + width / 2,
        pava_hard,
        width=width,
        color=PALETTE["green_main"],
        edgecolor="black",
        linewidth=0.8,
        hatch="///",
        zorder=3,
        label="+PAVA (hatched)",
    )
    ax1.axhline(
        obs_maj_hard_pct,
        color=PALETTE["gray_dark"],
        linestyle="--",
        linewidth=0.95,
        zorder=2,
    )
    ax1.text(
        -0.42,
        obs_maj_hard_pct - 2.0,
        f"Obs. maj. HARD: {obs_maj_hard_pct:.1f}%",
        ha="left",
        va="top",
        fontsize=6.1,
        color=PALETTE["gray_dark"],
        bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.92),
        zorder=6,
    )
    for bars, vals in ((b1_raw, raw_hard), (b1_pava, pava_hard)):
        for bar, val in zip(bars, vals, strict=True):
            if 0 <= obs_maj_hard_pct - val < 10:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val - 3.8,
                    f"{val:.1f}%",
                    ha="center",
                    va="top",
                    fontsize=7.0,
                    fontweight="bold",
                    color="white",
                    bbox=dict(
                        boxstyle="square,pad=0.06",
                        facecolor=bar.get_facecolor(),
                        edgecolor="none",
                        alpha=1.0,
                    ),
                    zorder=6,
                )
            else:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 2.2,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.92),
                    zorder=6,
                )
    ax1.set_ylim(0.0, 114.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("HARD tire recommended (%)")
    ax1.set_title(f"(a) HARD selection (N={n_primary}, global grid)")
    ax1.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)

    b2_raw = ax2.bar(
        x - width / 2,
        raw_gap,
        width=width,
        color=PALETTE["blue_soft"],
        edgecolor="black",
        linewidth=0.8,
        zorder=3,
    )
    b2_pava = ax2.bar(
        x + width / 2,
        pava_gap,
        width=width,
        color=PALETTE["green_main"],
        edgecolor="black",
        linewidth=0.8,
        hatch="///",
        zorder=3,
    )
    ax2.scatter(
        np.concatenate([x - width / 2, x + width / 2]),
        raw_med + pava_med,
        color=PALETTE["amber"],
        edgecolor="black",
        linewidth=0.6,
        marker="D",
        s=26,
        zorder=5,
        label="Median (diamond)",
    )
    for bars, vals, meds in ((b2_raw, raw_gap, raw_med), (b2_pava, pava_gap, pava_med)):
        for bar, val, med in zip(bars, vals, meds, strict=True):
            label_y = min(val * 0.55, med - 1.2)
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                label_y,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=6.8,
                fontweight="bold",
                color="#1E2530",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
                zorder=4,
            )
    ax2.set_ylim(0.0, 11.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylabel("First-stop deviation (laps)")
    ax2.set_title(f"(b) First-stop gap (all arms: {stop_match_pct:.1f}% match)")
    ax2.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.6,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90), pad=0.8)
    return _save_dual(fig, out_dir, "fig4_route_a_factorial")


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    header: str,
    lines: list[str],
    *,
    header_color: str,
    face_color: str,
    edge_color: str,
    header_h: float = 5.4,
    body_fontsize: float = 6.05,
    header_fontsize: float = 6.6,
) -> None:
    """Draw a workflow box with a light separator and an accent title."""
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="square,pad=0.2",
        facecolor=face_color,
        edgecolor=edge_color,
        linewidth=0.85,
        zorder=2,
    )
    ax.add_patch(outer)
    hdr = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="square,pad=0.2",
        facecolor="#F0F2F2",
        edgecolor=edge_color,
        linewidth=0.7,
        zorder=3,
    )
    ax.add_patch(hdr)
    ax.text(
        x + w / 2.0,
        y + h - header_h / 2.0,
        header,
        ha="center",
        va="center",
        color=header_color,
        fontsize=header_fontsize,
        fontweight="bold",
        zorder=4,
    )
    body_top = y + h - header_h - 1.2
    body_h = max(1.0, h - header_h - 1.6)
    step = body_h / max(1, len(lines))
    for idx, line in enumerate(lines):
        ly = body_top - (idx + 0.5) * step
        ax.text(
            x + 1.4,
            ly,
            line,
            ha="left",
            va="center",
            color="#1E2530",
            fontsize=body_fontsize,
            zorder=4,
        )


def plot_fig_overview_pipeline(metrics: dict, out_dir: Path) -> dict[str, str]:
    """Plot full-width Figure 1 overview: schematic + frozen 2025 & Dev Route A evidence."""
    _configure_style()
    fig = plt.figure(figsize=(5.6, 5.25))
    gs = GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[1.34, 1.48, 1.32],
        hspace=0.54,
        wspace=0.36,
    )

    # Panel (a): Full-width explanatory schematic (inputs -> latent ODE -> separated branches)
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0.0, 100.0)
    ax_a.set_ylim(1.0, 39.0)
    ax_a.axis("off")
    ax_a.text(
        0.0,
        37.6,
        "(a) Supported public inputs, two-state ODE, and separated evaluation pathways",
        ha="left",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#1A2230",
    )

    _draw_box(
        ax_a,
        0.4,
        5.2,
        25.8,
        29.6,
        "Public Telemetry",
        [
            r"Fuel-adj. lap time $y_{s,i}$",
            r"Compound $c \in \{\mathrm{C1..C5}\}$",
            r"Accel. proxy $q$ (train-scaled)",
            r"Past-only history ($i \leq t_0$)",
            r"Unobserved: $T_{\mathrm{bulk}}$, wear",
        ],
        header_color=PALETTE["gray_dark"],
        face_color="#FFFFFF",
        edge_color=PALETTE["gray_mid"],
        header_h=5.2,
    )

    _draw_box(
        ax_a,
        30.4,
        5.2,
        30.8,
        29.6,
        "Latent Thermal-Wear ODE (M2)",
        [
            r"$\mathrm{d}h/\mathrm{d}\tau = k_c(q - h)$, $h(0){=}w(0){=}0$",
            r"$\mathrm{d}w/\mathrm{d}\tau = \rho_c(1 + \kappa\,\mathrm{ReLU}(h - h_{\mathrm{opt},c}))$",
            r"$\hat{y}_s = b_s + \gamma_c(h - h_{\mathrm{opt},c})^2 + w$",
            "Dev: 6-fold CV (40 races)",
            "2025 frozen: 30-mem unit / sev.-scaled",
        ],
        header_color=PALETTE["blue_main"],
        face_color="#FFFFFF",
        edge_color="#A5ADB0",
        header_h=5.2,
    )

    _draw_box(
        ax_a,
        66.8,
        20.8,
        32.8,
        14.0,
        "Past-Only Rolling Forecasts",
        [
            "Raw anchored member shapes (no PAVA)",
            "2025 C1-C5: 20 dry races, n=7,086 (H=5)",
        ],
        header_color=PALETTE["blue_soft"],
        face_color="#FFFFFF",
        edge_color="#A5ADB0",
        header_h=4.5,
        body_fontsize=5.85,
        header_fontsize=6.35,
    )

    _draw_box(
        ax_a,
        66.8,
        5.2,
        32.8,
        14.0,
        "Retrospective Strategy Sim.",
        [
            "Emp. offsets + PAVA tables (256 CRN)",
            "Dev N=29 | 2025 N=16 (rank stab. M2-scaled)",
        ],
        header_color=PALETTE["green_main"],
        face_color="#FFFFFF",
        edge_color="#A5ADB0",
        header_h=4.5,
        body_fontsize=5.85,
        header_fontsize=6.35,
    )

    arrow_kw = dict(arrowstyle="-|>,head_length=3.5,head_width=2.0", color="#41494D", lw=0.95, zorder=5)
    ax_a.add_patch(FancyArrowPatch((26.5, 20.0), (30.1, 20.0), **arrow_kw))
    ax_a.plot([61.5, 64.0], [20.0, 20.0], color="#41494D", lw=0.95, zorder=5)
    ax_a.plot([64.0, 64.0], [12.2, 27.8], color="#41494D", lw=0.95, zorder=5)
    ax_a.add_patch(FancyArrowPatch((64.0, 27.8), (66.5, 27.8), **arrow_kw))
    ax_a.add_patch(FancyArrowPatch((64.0, 12.2), (66.5, 12.2), **arrow_kw))

    ax_a.text(
        50.0,
        2.4,
        (
            "Cohorts differ by branch (Dev 2023-24 vs. frozen 2025; unit vs. sev.-scaled); "
            "arrows show workflow paths, not one sample."
        ),
        ha="center",
        va="center",
        fontsize=5.75,
        style="italic",
        color="#4B5563",
    )

    # Panel (b): Frozen 2025 h=5 point RMSE vs CRPS + 90% PI width (matched n=7,086)
    ax_b = fig.add_subplot(gs[1, 0])
    h25 = metrics["holdout_2025"]
    h5 = h25["forecasts_primary"]["horizons"]["5"]
    paired_h5 = h25["forecasts_primary"]["paired"]["5"]
    models_b = [
        ("B0_unit", "B0-unit", PALETTE["gray_dark"]),
        ("R2_unit", "M2-unit", PALETTE["blue_main"]),
        ("R2_h2", "M2-scaled", PALETTE["amber"]),
    ]
    xb = np.arange(len(models_b))
    wb = 0.34
    rmses = [float(h5[k]["rmse"]) for k, _, _ in models_b]
    crpss = [float(h5[k]["crps"]) for k, _, _ in models_b]
    widths = [float(h5[k]["width_90"]) for k, _, _ in models_b]
    covs = [float(h5[k]["coverage_90"]) * 100.0 for k, _, _ in models_b]
    b_colors = [c for _, _, c in models_b]

    bars_rmse = ax_b.bar(
        xb - wb / 2,
        rmses,
        width=wb,
        color=b_colors,
        edgecolor="black",
        linewidth=0.75,
        zorder=3,
    )
    bars_crps = ax_b.bar(
        xb + wb / 2,
        crpss,
        width=wb,
        color=b_colors,
        alpha=0.58,
        edgecolor="black",
        linewidth=0.75,
        hatch="///",
        zorder=3,
    )
    for bar, val in zip(bars_rmse, rmses, strict=True):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.022,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontweight="bold",
        )
    for bar, val in zip(bars_crps, crpss, strict=True):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.022,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
        )
    xlabels_b = [
        f"{lbl}\nW90: {w:.2f}s\n({cov:.1f}%)"
        for (_, lbl, _), w, cov in zip(models_b, widths, covs, strict=True)
    ]
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(xlabels_b, fontsize=6.4)
    ax_b.set_ylim(0.0, 1.28)
    ax_b.set_ylabel("Error / CRPS (s)", fontsize=7.8)
    n_h5 = int(h5["R2_unit"]["n_forecasts"])
    n_ev = int(h5["R2_unit"]["n_events"])
    ax_b.set_title(
        f"(b) 2025 H=5 forecasts ({n_ev} races, n={n_h5:,})",
        fontsize=8.0,
        fontweight="bold",
        pad=5,
    )
    ax_b.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)

    p_rmse = Patch(facecolor="#9CA3AF", edgecolor="black", linewidth=0.75, label="RMSE (solid)")
    p_crps = Patch(
        facecolor="#D1D5DB",
        edgecolor="black",
        linewidth=0.75,
        hatch="///",
        label="CRPS (hatched)",
    )
    ax_b.legend(
        handles=[p_rmse, p_crps],
        frameon=False,
        loc="upper left",
        ncol=2,
        fontsize=6.05,
        columnspacing=0.7,
        handlelength=1.3,
    )
    r2_vs_b0 = paired_h5["R2_unit_vs_B0_unit"]

    def _fmt_signed_pct(val: float) -> str:
        return f"{val:+.2f}".replace("-", "\u2212")

    ax_b.text(
        0.5,
        0.79,
        (
            f"M2-unit vs B0-unit: {_fmt_signed_pct(r2_vs_b0['rel_rmse_reduction'] * 100)}% "
            f"[{_fmt_signed_pct(r2_vs_b0['ci95_low'] * 100)}, "
            f"{_fmt_signed_pct(r2_vs_b0['ci95_high'] * 100)}]%"
        ),
        transform=ax_b.transAxes,
        ha="center",
        va="center",
        fontsize=5.8,
        color="#1E2530",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6),
    )

    # Panel (c): Dev 2023-24 Route A same-cohort calibration (N=29)
    ax_c = fig.add_subplot(gs[1, 1])
    arms = metrics["route_a"]["arms"]
    obs_maj_hard_pct = (
        float(
            metrics["posthoc_diagnostics"]["observed_hard_usage"]["dev_primary_29"][
                "majority_hard_races_rate"
            ]
        )
        * 100.0
    )
    n_dev = int(metrics["route_a"]["primary_events"])
    cal_specs = [
        ("global_m2_v1_db_0.3_mean", "Assumed\nraw", PALETTE["amber"], ""),
        ("global_m2_pava_db_0.30_mean", "Assumed\n+PAVA", PALETTE["amber"], "///"),
        ("global_m2_emp_unproj_mean", "Emp.\nraw", PALETTE["blue_main"], ""),
        ("global_m2_emp_pava_mean", "Emp.\n+PAVA", PALETTE["blue_main"], "///"),
    ]
    xc = np.arange(len(cal_specs))
    hard_vals = [float(arms[k]["hard_usage_rate"]) * 100.0 for k, _, _, _ in cal_specs]
    match_vals = [float(arms[k]["modal_stop_agreement_rate"]) * 100.0 for k, _, _, _ in cal_specs]
    ax_c.axhline(
        obs_maj_hard_pct,
        color=PALETTE["gray_dark"],
        linestyle="--",
        linewidth=0.95,
        zorder=2,
    )
    ax_c.text(
        -0.42,
        obs_maj_hard_pct - 2.2,
        f"Obs. maj. HARD: {obs_maj_hard_pct:.1f}%",
        ha="left",
        va="top",
        fontsize=5.6,
        color=PALETTE["gray_dark"],
        bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.92),
        zorder=6,
    )
    for idx, (_, _, col, hatch) in enumerate(cal_specs):
        ax_c.bar(
            xc[idx],
            hard_vals[idx],
            width=0.58,
            color=col,
            edgecolor="black",
            linewidth=0.75,
            hatch=hatch,
            zorder=3,
        )
        if 0 <= obs_maj_hard_pct - hard_vals[idx] < 10:
            ax_c.text(
                xc[idx],
                hard_vals[idx] - 4.0,
                f"{hard_vals[idx]:.1f}%",
                ha="center",
                va="top",
                fontsize=6.4,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="square,pad=0.06", facecolor=col, edgecolor="none", alpha=1.0),
                zorder=6,
            )
            continue
        if abs(hard_vals[idx] - match_vals[idx]) < 7.0:
            text_y = max(hard_vals[idx], match_vals[idx]) + 5.2
        else:
            text_y = hard_vals[idx] + 2.4
        ax_c.text(
            xc[idx],
            text_y,
            f"{hard_vals[idx]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontweight="bold" if idx in (0, 3) else "normal",
            bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=6,
        )
    (match_line,) = ax_c.plot(
        xc,
        match_vals,
        color=PALETTE["gray_dark"],
        linestyle="--",
        linewidth=1.0,
        marker="D",
        markersize=3.8,
        markerfacecolor=PALETTE["amber"],
        markeredgecolor="black",
        markeredgewidth=0.5,
        zorder=5,
        label=f"Stop match ({match_vals[0]:.1f}%)",
    )
    p_raw = Patch(facecolor="white", edgecolor="black", linewidth=0.75, label="Raw (solid)")
    p_pava = Patch(facecolor="white", edgecolor="black", linewidth=0.75, hatch="///", label="+PAVA (///)")
    p_ass = Patch(facecolor=PALETTE["amber"], edgecolor="black", linewidth=0.75, label="Assumed")
    p_emp = Patch(facecolor=PALETTE["blue_main"], edgecolor="black", linewidth=0.75, label="Empirical")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl, _, _ in cal_specs], fontsize=6.6)
    ax_c.set_ylim(0.0, 134.0)
    ax_c.set_ylabel("Rate across races (%)", fontsize=7.8)
    ax_c.set_title(
        f"(c) Dev 2023-24 calibration (N={n_dev})",
        fontsize=8.0,
        fontweight="bold",
        pad=5,
    )
    ax_c.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax_c.legend(
        handles=[p_raw, p_pava, p_ass, p_emp, match_line],
        frameon=False,
        loc="upper left",
        ncol=2,
        fontsize=5.55,
        columnspacing=0.65,
        handlelength=1.25,
        labelspacing=0.22,
    )

    # Panel (d): Frozen 2025 paired first-stop gap differences (95% CI)
    ax_d = fig.add_subplot(gs[2, 0])
    sp = h25["strategy_primary"]
    p_all = sp["paired_all"]["r2_unit_vs_b0_unit"]
    p_cln = sp["paired_primary_clean"]["r2_unit_vs_b0_unit"]
    p_h2 = sp["paired_all"]["r2_h2_vs_r2_unit"]
    forest_rows = [
        ("M2-unit - B0-unit\nPrimary (N=16)", p_all, PALETTE["blue_main"], "o"),
        ("M2-unit - B0-unit\nClean (N=13)", p_cln, PALETTE["blue_soft"], "s"),
        ("M2-scaled - M2-unit\nPrimary (N=16)", p_h2, PALETTE["amber"], "^"),
    ]
    yd = np.arange(len(forest_rows))[::-1]
    ax_d.axvline(0.0, color=PALETTE["gray_dark"], linestyle="--", linewidth=0.9, zorder=1)
    for y_pos, (_, row, col, mkr) in zip(yd, forest_rows, strict=True):
        est = float(row["gap_diff_mean_laps"])
        lo = float(row["gap_diff_ci95_low"])
        hi = float(row["gap_diff_ci95_high"])
        hi_rounded = round(hi, 2)
        hi_str = f"{hi:+.3f}" if (hi_rounded == 0.0 and hi < 0.0) else f"{hi_rounded:+.2f}"
        ax_d.errorbar(
            est,
            y_pos,
            xerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
            fmt=mkr,
            color=col,
            ecolor=col,
            elinewidth=1.25,
            capsize=2.8,
            markersize=4.5,
            markeredgecolor="black",
            markeredgewidth=0.5,
            zorder=4,
        )
        text_x = max(est, 1.35) if est > 0 else est
        ax_d.text(
            text_x,
            y_pos + 0.25,
            f"{est:+.2f} [{lo:+.2f}, {hi_str}]",
            ha="center",
            va="bottom",
            fontsize=6.0,
            color="#1E2530",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=1.0),
            zorder=5,
        )
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([lbl for lbl, _, _, _ in forest_rows], fontsize=6.4)
    ax_d.set_xlim(-6.0, 3.7)
    ax_d.set_ylim(-0.55, 2.75)
    ax_d.set_xlabel("First-stop gap diff (laps, <0 closer)", fontsize=7.5)
    ax_d.set_title(
        "(d) 2025 strategy gap (95% paired CI)",
        fontsize=8.0,
        fontweight="bold",
        pad=5,
    )
    ax_d.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)

    # Panel (e): Frozen 2025 R2_h2 H4 rank stability & objective sensitivity (N=16)
    ax_e = fig.add_subplot(gs[2, 1])
    h4_25 = sp["h4_all"]
    diag = h25["diagnostics"]
    e_specs = [
        ("Det.\nsingle-mem.", h4_25["global_boot_r2_single1_point"], PALETTE["red_main"]),
        ("30-mem. Ens.\nboot. (mean)", h4_25["global_boot_r2_ens30_mean"], PALETTE["blue_main"]),
        ("30-mem. Ens.\nboot. (p90)", h4_25["global_boot_r2_ens30_p90"], PALETTE["blue_soft"]),
        ("30-mem. Ens.\npit-loss shift", h4_25["global_pit_shift_r2_h2_mean"], PALETTE["green_main"]),
    ]
    xe = np.arange(len(e_specs))
    e_means = [float(row["mean_tau"]) for _, row, _ in e_specs]
    e_mins = [float(row["min_tau"]) for _, row, _ in e_specs]
    e_cols = [c for _, _, c in e_specs]
    ax_e.bar(
        xe,
        e_means,
        width=0.52,
        color=e_cols,
        edgecolor="black",
        linewidth=0.75,
        alpha=0.92,
        zorder=3,
    )
    min_sc = ax_e.scatter(
        xe,
        e_mins,
        color=PALETTE["amber"],
        edgecolor="black",
        linewidth=0.55,
        marker="D",
        s=24,
        zorder=5,
        label=r"Min $\tau_K$",
    )
    for idx, m_val in enumerate(e_means):
        top_y = max(m_val, e_mins[idx]) + 0.042
        ax_e.text(idx, top_y, f"{m_val:.3f}", ha="center", va="bottom", fontsize=6.2)
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels([lbl for lbl, _, _ in e_specs], fontsize=5.3)
    ax_e.set_ylim(0.0, 1.28)
    ax_e.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_e.set_ylabel(r"Kendall $\tau_K$ (M2-scaled)", fontsize=7.8)
    ax_e.set_title(
        "(e) 2025 M2-scaled stability (N=16)",
        fontsize=8.0,
        fontweight="bold",
        pad=5,
    )
    ax_e.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    p_mean = Patch(facecolor="#9CA3AF", edgecolor="black", linewidth=0.75, label=r"Mean $\tau_K$")
    ax_e.legend(
        handles=[p_mean, min_sc],
        frameon=False,
        loc="upper left",
        ncol=2,
        fontsize=6.0,
        columnspacing=0.6,
        handlelength=1.2,
    )
    diff_w = int(diag["r2_h2_mean_vs_p90_diff_winner"])
    diff_s = int(diag["r2_h2_mean_vs_p90_diff_stops"])
    tot_w = int(diag["r2_h2_mean_vs_p90_total"])
    ax_e.text(
        0.5,
        -0.31,
        f"Mean vs p90: {diff_w}/{tot_w} winner flips ({diff_s}/{tot_w} stops)",
        transform=ax_e.transAxes,
        ha="center",
        va="top",
        fontsize=5.75,
        color="#41494D",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAFAF9", edgecolor="#B8B9B8", lw=0.65),
        zorder=6,
    )

    fig.subplots_adjust(left=0.10, right=0.985, top=0.965, bottom=0.115)
    pos_a = ax_a.get_position()
    ax_a.set_position([-0.035, pos_a.y0, 1.020, pos_a.height])
    return _save_dual(fig, out_dir, "fig_overview_pipeline")


def build_paper_figures(repo_root: Path, out_dir: Path | None = None) -> dict[str, object]:
    """Build all paper PDF/PNG/SVG figures and record SHA-256 provenance."""
    target_dir = out_dir if out_dir is not None else repo_root / "paper" / "figures"
    target_dir.mkdir(parents=True, exist_ok=True)
    metrics = collect_paper_metrics(repo_root)

    overview_hashes = plot_fig_overview_pipeline(metrics, target_dir)
    fig1_hashes = plot_fig1_s1_and_g1(metrics, target_dir)
    fig2_hashes = plot_fig2_route_a_strategy(metrics, target_dir)
    fig3_hashes = plot_fig3_stage2_loco_pooled(metrics, target_dir)
    fig4_hashes = plot_fig4_route_a_factorial(metrics, target_dir)
    manifest = {
        "schema": "apexpinn.paper_figures/v1",
        "source_hash_normalization": "lf",
        "design_reference": {
            "source": "https://github.com/ChenLiu-1996/figures4papers",
            "commit": "daa2833f03878454cb9b6ad3f9ecb68acad36ade",
            "references_consulted": [
                "scientific-figure-making/SKILL.md",
                "scientific-figure-making/references/design-theory.md",
                "scientific-figure-making/references/api.md",
                "scientific-figure-making/references/common-patterns.md",
            ],
            "adaptations": (
                "NeurIPS single-column 5.6 in width, Arial/Helvetica/DejaVu Sans fallback stack, "
                "minimalist top/right-spineless axes, semantic muted palette with black bar edges and "
                "print-safe diagonal hatching (///), multi-panel composite Figure 1 (fig_overview_pipeline) "
                "pairing a flat vector workflow schematic with explicitly cohort-separated frozen 2025 "
                "and Dev Route A evidence panels, dedicated top shared legend for fig4, paired 95% "
                "bootstrap CIs vs M2_v1 and B0 point estimates in Figure 3a, HARD labels clear of the "
                "observed benchmark line, and vector PDF "
                "(for pdflatex inclusion, fonttype 42) paired with 300 dpi "
                "PNG and editable SVG (svg.fonttype='none')."
            ),
        },
        "sources": metrics["sources"],
        "figures": {
            "fig_overview_pipeline": overview_hashes,
            "fig1_s1_identifiability": fig1_hashes,
            "fig2_strategy_route_a": fig2_hashes,
            "fig3_stage2_loco_pooled": fig3_hashes,
            "fig4_route_a_factorial": fig4_hashes,
        },
    }
    write_json(target_dir / "sources.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = build_paper_figures(args.repo.resolve(), args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
