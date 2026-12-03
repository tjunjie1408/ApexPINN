"""Generate NeurIPS vector PDF and 300 dpi PNG figures under paper/figures/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from apexpinn.cloud.artifacts import digest, write_json
from apexpinn.eval.paper_artifacts import collect_paper_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_soft": "#3775BA",
    "green_main": "#2E7D5B",
    "red_main": "#B64342",
    "gray_dark": "#3E4752",
    "gray_mid": "#7B848F",
    "amber": "#C97A00",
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
        }
    )


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> dict[str, str]:
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.04)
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
    ax1.axhline(15.0, color=PALETTE["gray_dark"], linestyle="--", linewidth=0.8, label=r"O6 $\rho$ tol (15%)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.08, 4500.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("|Relative error| (%, log)")
    ax1.set_title("(a) Synthetic S1b recovery (0.05 s, seed 0)")
    ax1.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax1.legend(frameon=False, loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.4)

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
    ax2.set_ylim(0.68, 9.5)
    ax2.set_xticks(horizons)
    ax2.set_xlabel("Forecast horizon h (laps)")
    ax2.set_ylabel("Pooled 6-fold RMSE (s, log)")
    ax2.set_title(r"(b) Real G1 baselines ($\phi_{\mathrm{mid}}$, 40 events)")
    ax2.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax2.legend(frameon=False, loc="upper left", ncol=2)

    fig.tight_layout(pad=0.8)
    return _save_dual(fig, out_dir, "fig1_s1_identifiability")


def plot_fig2_route_a_strategy(metrics: dict, out_dir: Path) -> dict[str, str]:
    """Plot Route A zero-fit HARD usage restoration and H4 rank stability."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.55))

    arms = metrics["route_a"]["arms"]
    arm_keys = [
        ("global_m2_v1_db_0.3_mean", "M2 v1\n(db=0.3)", PALETTE["red_main"]),
        ("global_m2_emp_pava_mean", "M2 emp.\n+PAVA", PALETTE["blue_main"]),
        ("global_m2_emp_pava_p90", "M2 emp.\nPAVA p90", PALETTE["green_main"]),
        ("global_b0_emp_pava_mean", "B0 emp.\n+PAVA", PALETTE["gray_mid"]),
    ]
    xs = np.arange(len(arm_keys))
    hard_pct = [float(arms[k]["hard_usage_rate"]) * 100.0 for k, _, _ in arm_keys]
    colors = [c for _, _, c in arm_keys]
    bars = ax1.bar(xs, hard_pct, width=0.56, color=colors)
    for bar, val in zip(bars, hard_pct, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.0,
        )
    ax1.set_ylim(0.0, 114.0)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl, _ in arm_keys])
    ax1.set_ylabel("HARD tire recommended (%)")
    ax1.set_title("(a) HARD compound restoration (N=29 / 28)")
    ax1.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)

    h4 = metrics["route_a"]["h4"]
    h4_specs = [
        ("Single\nM2 boot.", h4["global_boot_m2_single1_point"], PALETTE["red_main"]),
        ("Ens-5 M2\nmean boot.", h4["global_boot_m2_ens5_mean"], PALETTE["blue_main"]),
        ("Ens-5 M2\np90 boot.", h4["global_boot_m2_ens5_p90"], PALETTE["green_main"]),
        ("Ens-5 M2\npit shift", h4["global_pit_shift_m2_ens_mean"], PALETTE["gray_dark"]),
    ]
    x2 = np.arange(len(h4_specs))
    means = [float(row["mean_tau"]) for _, row, _ in h4_specs]
    mins = [float(row["min_tau"]) for _, row, _ in h4_specs]
    c2 = [c for _, _, c in h4_specs]
    ax2.bar(x2, means, width=0.55, color=c2, alpha=0.9, label="Mean tau")
    ax2.scatter(
        x2,
        mins,
        color=PALETTE["amber"],
        edgecolor="black",
        linewidth=0.5,
        zorder=5,
        s=26,
        label="Min tau",
    )
    for idx, m_val in enumerate(means):
        ax2.text(idx, m_val + 0.012, f"{m_val:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax2.set_ylim(0.48, 1.18)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _, _ in h4_specs])
    ax2.set_ylabel(r"Kendall rank correlation $\tau$")
    ax2.set_title("(b) H4 strategy rank stability (N=29)")
    ax2.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax2.legend(frameon=False, loc="upper left", ncol=2, columnspacing=0.8)

    fig.tight_layout(pad=0.8)
    return _save_dual(fig, out_dir, "fig2_strategy_route_a")


def plot_fig3_stage2_loco_pooled(metrics: dict, out_dir: Path) -> dict[str, str]:
    """Plot Stage 2 per-fold & pooled h=5 RMSE reductions and pooled strategy trade-offs."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.65))

    st2 = metrics["stage2_pooled"]
    per_fold = st2["per_fold"]
    pooled_m2 = st2["horizons"]["5"]["references"]["M2_v1"]
    pooled_b0 = st2["horizons"]["5"]["references"]["B0"]

    labels = [row["fold"] for row in per_fold] + ["Pooled\n(6)"]
    m2_est = [float(row["h5_vs_m2_v1"]["rel_rmse_reduction"]) * 100.0 for row in per_fold] + [
        float(pooled_m2["rel_rmse_reduction"]) * 100.0
    ]
    m2_lo = [float(row["h5_vs_m2_v1"]["ci95_low"]) * 100.0 for row in per_fold] + [
        float(pooled_m2["ci95_low"]) * 100.0
    ]
    m2_hi = [float(row["h5_vs_m2_v1"]["ci95_high"]) * 100.0 for row in per_fold] + [
        float(pooled_m2["ci95_high"]) * 100.0
    ]
    b0_est = [float(row["h5_vs_b0"]["rel_rmse_reduction"]) * 100.0 for row in per_fold] + [
        float(pooled_b0["rel_rmse_reduction"]) * 100.0
    ]
    is_high_lr = [float(row["learning_rate"]) >= 0.01 for row in per_fold] + [False]

    x = np.arange(len(labels))
    ax1.axvspan(3.55, 5.45, color="#FBEAEA", alpha=0.65, zorder=0, label="High-LR (0.1) collapse")
    ax1.axhline(0.0, color=PALETTE["gray_dark"], linestyle="-", linewidth=0.75, zorder=1)
    ax1.axhline(-2.0, color=PALETTE["amber"], linestyle="--", linewidth=0.85, zorder=1, label="Gate -2%")

    for idx in range(len(labels)):
        err = [[max(0.0, m2_est[idx] - m2_lo[idx])], [max(0.0, m2_hi[idx] - m2_est[idx])]]
        color = PALETTE["red_main"] if is_high_lr[idx] else PALETTE["blue_main"]
        marker = "s" if is_high_lr[idx] else ("D" if idx == len(labels) - 1 else "o")
        ax1.errorbar(
            x[idx] - 0.12,
            m2_est[idx],
            yerr=err,
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.0,
            capsize=2.5,
            markersize=4.2,
            zorder=4,
            label="vs M2_v1 (low-LR)" if idx == 0 else ("vs M2_v1 (lr=0.1)" if idx == 4 else None),
        )
    ax1.scatter(
        x + 0.14,
        b0_est,
        marker="^",
        s=26,
        color=PALETTE["gray_dark"],
        zorder=4,
        label="vs B0 mean",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(-31.5, 27.5)
    ax1.set_ylabel("h=5 RMSE reduction (%, 95% CI)")
    ax1.set_title("(a) Stage 2 h=5 parity by fold & LR regime")
    ax1.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax1.legend(frameon=False, loc="lower left", fontsize=6.0, ncol=2, columnspacing=0.6)

    arms = [
        ("M2 v1\n(db=0.3)", st2["v1_mean"], st2["h4_v1"], PALETTE["red_main"]),
        ("M2 emp.\n+PAVA", st2["pava_mean"], None, PALETTE["green_main"]),
        ("Route A\nraw", st2["raw_mean"], st2["h4_raw"], PALETTE["blue_main"]),
    ]
    bar_x = np.array([0.0 - 0.17, 1.0, 2.0 - 0.17])
    hard_vals = [float(a["hard_usage_rate"]) * 100.0 for _, a, _, _ in arms]
    bars = ax2.bar(bar_x, hard_vals, width=0.34, color=[c for _, _, _, c in arms])
    ax2.bar([], [], color=PALETTE["blue_soft"], label="HARD (%)")
    for bar, val in zip(bars, hard_vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.5,
        )
    ax2.set_ylim(0.0, 126.0)
    ax2.set_xticks(np.arange(len(arms)))
    ax2.set_xticklabels([lbl for lbl, _, _, _ in arms])
    ax2.set_ylabel("HARD compound usage (%)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    tau_x = [0, 2]
    tau_means = [
        float(st2["h4_v1"]["global_boot_m2_ens5_mean"]["mean_tau"]) * 100.0,
        float(st2["h4_raw"]["global_boot_m2_ens5_mean"]["mean_tau"]) * 100.0,
    ]
    tau_mins = [
        float(st2["h4_v1"]["global_boot_m2_ens5_mean"]["min_tau"]) * 100.0,
        float(st2["h4_raw"]["global_boot_m2_ens5_mean"]["min_tau"]) * 100.0,
    ]
    ax2_r.scatter(
        [idx + 0.18 for idx in tau_x],
        tau_means,
        color=PALETTE["gray_dark"],
        marker="o",
        s=34,
        zorder=5,
        label=r"H4 boot mean $\tau$ (x100)",
    )
    ax2_r.scatter(
        [idx + 0.18 for idx in tau_x],
        tau_mins,
        color=PALETTE["amber"],
        edgecolor="black",
        linewidth=0.5,
        marker="v",
        s=30,
        zorder=5,
        label=r"H4 boot min $\tau$ (x100)",
    )
    ax2_r.set_ylim(55.0, 112.0)
    ax2_r.set_ylabel(r"H4 Kendall $\tau$ (x100)")
    ax2.set_title("(b) Pooled Stage 2 strategy (N=29)")
    ax2.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    h_l, l_l = ax2.get_legend_handles_labels()
    h_r, l_r = ax2_r.get_legend_handles_labels()
    ax2.legend(h_l + h_r, l_l + l_r, frameon=False, loc="upper left", fontsize=6.0)

    fig.tight_layout(pad=0.8)
    return _save_dual(fig, out_dir, "fig3_stage2_loco_pooled")


def plot_fig4_route_a_factorial(metrics: dict, out_dir: Path) -> dict[str, str]:
    """Plot same-cohort Route A 2x2 factorial (offset x PAVA) HARD rate vs first-stop gap."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.75))

    arms = metrics["route_a"]["arms"]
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
        label="Raw (unprojected)",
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
        label="PAVA monotone",
    )
    for bars, vals in ((b1_raw, raw_hard), (b1_pava, pava_hard)):
        for bar, val in zip(bars, vals, strict=True):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 2.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.0,
            )
    ax1.set_ylim(0.0, 108.0)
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
        label="Median gap",
    )
    for bars, vals, meds in ((b2_raw, raw_gap, raw_med), (b2_pava, pava_gap, pava_med)):
        for bar, val, med in zip(bars, vals, meds, strict=True):
            label_y = max(val, med) + 0.45
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                label_y,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
            )
    ax2.set_ylim(0.0, 12.6)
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


def build_paper_figures(repo_root: Path, out_dir: Path | None = None) -> dict[str, object]:
    """Build all paper PDF/PNG/SVG figures and record SHA-256 provenance."""
    target_dir = out_dir if out_dir is not None else repo_root / "paper" / "figures"
    target_dir.mkdir(parents=True, exist_ok=True)
    metrics = collect_paper_metrics(repo_root)

    fig1_hashes = plot_fig1_s1_and_g1(metrics, target_dir)
    fig2_hashes = plot_fig2_route_a_strategy(metrics, target_dir)
    fig3_hashes = plot_fig3_stage2_loco_pooled(metrics, target_dir)
    fig4_hashes = plot_fig4_route_a_factorial(metrics, target_dir)
    manifest = {
        "schema": "apexpinn.paper_figures/v1",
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
                "print-safe diagonal hatching (///), dedicated top shared legend for fig4, paired 95% "
                "bootstrap CIs, and vector PDF (for pdflatex inclusion, fonttype 42) paired with 300 dpi "
                "PNG and editable SVG (svg.fonttype='none')."
            ),
        },
        "sources": metrics["sources"],
        "figures": {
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
