from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "teal": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "slate": "#4D4D4D",
    "light_gray": "#EFEFEF",
}

T_MS_DEFAULT = 15.0
GAMMA_CRIT_5MODE = -np.log((np.sqrt(5.0) + 1.0) / 4.0) / T_MS_DEFAULT
GAMMA_CRIT_3MODE = -np.log(1.0 / (3.0 * np.sqrt(5.0) - 5.0)) / T_MS_DEFAULT


def configure_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "stixsans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.linestyle": ":",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Expected sweep CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_visibility_cliff(in_dir: Path, out_dir: Path) -> None:
    rows = _read_csv(in_dir / "sweep5_visibility_cliff.csv")

    grouped: dict[tuple[str, float], list[dict[str, str]]] = defaultdict(list)
    p_dark_set: set[float] = set()
    for r in rows:
        pd_val = float(r["p_dark"])
        p_dark_set.add(pd_val)
        grouped[(r["dephase_mode"], pd_val)].append(r)

    p_darks = sorted(p_dark_set)
    colors = [
        PALETTE["blue"],
        PALETTE["teal"],
        PALETTE["orange"],
        PALETTE["purple"],
        PALETTE["vermilion"],
    ]
    markers = ["o", "s", "^", "D", "v"]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.15), sharey=True, constrained_layout=True)
    panels = [
        ("physical_5mode", "(a) Physical 5-Mode Dephasing", GAMMA_CRIT_5MODE),
        ("subspace_3mode", "(b) Protected 3-Mode Subspace Dephasing", GAMMA_CRIT_3MODE),
    ]

    for ax, (mode, title, g_crit) in zip(axes, panels):
        ax.axhspan(-1.6, 0.0, color=PALETTE["light_gray"], alpha=0.85, zorder=0)
        ax.axhline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=0.9, zorder=1)
        ax.axvline(g_crit, color=PALETTE["vermilion"], linestyle="-.", linewidth=1.0, zorder=2)

        for idx, p_d in enumerate(p_darks):
            sub = sorted(grouped[(mode, p_d)], key=lambda x: float(x["gamma_per_ms"]))
            if not sub:
                continue
            gammas = np.array([float(x["gamma_per_ms"]) for x in sub])
            exact_dc = np.array([float(x["exact_Delta_C"]) for x in sub])
            emp_dc = np.array([float(x["emp_Delta_C"]) for x in sub])
            ci_low = np.array([float(x["ci95_low"]) for x in sub])
            ci_high = np.array([float(x["ci95_high"]) for x in sub])

            yerr_low = np.maximum(0.0, emp_dc - ci_low)
            yerr_high = np.maximum(0.0, ci_high - emp_dc)
            col = colors[idx % len(colors)]
            mk = markers[idx % len(markers)]

            ax.plot(gammas, exact_dc, color=col, linewidth=1.3, zorder=3)
            ax.errorbar(
                gammas,
                emp_dc,
                yerr=[yerr_low, yerr_high],
                fmt=mk,
                color=col,
                markersize=3.6,
                elinewidth=0.9,
                capsize=2.0,
                label=rf"$p_{{\mathrm{{dark}}}} = {p_d:.2f}$",
                zorder=4,
            )

        ax.set_title(title, loc="left")
        ax.set_xlabel(r"Dephasing rate $\gamma$ ($\mathrm{ms}^{-1}$, $T = 15\ \mathrm{ms}$)")
        ax.set_ylim(-0.65, 1.08)

        if mode == "physical_5mode":
            tx, ha = g_crit + 0.0018, "left"
        else:
            tx, ha = g_crit - 0.0065, "right"
        ax.annotate(
            rf"$\gamma_{{\mathrm{{crit}}}} = {g_crit:.4f}$",
            xy=(g_crit, 0.88),
            xytext=(tx, 0.88),
            fontsize=7.4,
            color=PALETTE["vermilion"],
            va="center",
            ha=ha,
        )
        ax.text(
            0.97,
            0.05,
            r"Non-contextual ($\Delta_C \leq 0$)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.2,
            color=PALETTE["slate"],
            style="italic",
        )

    axes[0].set_ylabel(r"CbD contextuality excess $\Delta_C$")
    axes[1].legend(title="Dark-spike rate", title_fontsize=7.5, loc="upper right")

    _save_fig(fig, out_dir, "fig1_visibility_cliff")


def plot_fig2_adaptation_vs_drift(in_dir: Path, out_dir: Path) -> None:
    rows_6a = _read_csv(in_dir / "sweep6a_adaptation_rejection.csv")
    rows_6b = _read_csv(in_dir / "sweep6b_basis_drift.csv")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 3.2), constrained_layout=True)

    by_tonic: dict[float, list[dict[str, str]]] = defaultdict(list)
    for r in rows_6a:
        by_tonic[float(r["w_adapt_tonic"])].append(r)

    tonics = sorted(by_tonic.keys())
    selected_tonics = [tonics[0]] if len(tonics) == 1 else [tonics[0], tonics[-1]]
    line_styles = ["-", "--"]

    ax_a.axhspan(0.0, 2.5, color="#FFF2E0", alpha=0.65, zorder=0)
    ax_a.axhline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=0.9, zorder=1)

    for idx, tonic in enumerate(selected_tonics):
        sub = sorted(by_tonic[tonic], key=lambda x: float(x["w_inhib_spike"]))
        w_inh = np.array([float(x["w_inhib_spike"]) for x in sub])
        naive = np.array([float(x["naive_excess"]) for x in sub])
        delta_c = np.array([float(x["Delta_C"]) for x in sub])
        ls = line_styles[idx % len(line_styles)]
        suffix = rf" ($w_{{\mathrm{{tonic}}}}={tonic:.1f}$)"

        ax_a.plot(
            w_inh,
            naive,
            color=PALETTE["vermilion"],
            linestyle=ls,
            marker="o",
            markersize=3.4,
            linewidth=1.4,
            label=r"Naive KCBS ($S_{\mathrm{odd}}-3$)" + suffix,
            zorder=4,
        )
        ax_a.plot(
            w_inh,
            delta_c,
            color=PALETTE["blue"],
            linestyle=ls,
            marker="s",
            markersize=3.4,
            linewidth=1.4,
            label=r"CbD ($\Delta_C$)" + suffix,
            zorder=4,
        )

    ax_a.set_title("(a) Model B1: Classical Adaptation Rejection", loc="left")
    ax_a.set_xlabel(r"Lateral inhibitory weight $w_{\mathrm{inhib}}$")
    ax_a.set_ylabel("Excess over classical bound")
    ax_a.set_ylim(-7.6, 2.2)
    ax_a.text(
        0.04,
        0.93,
        "False-positive zone (> 0)",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color=PALETTE["vermilion"],
        style="italic",
    )
    ax_a.legend(loc="center left", bbox_to_anchor=(0.02, 0.49), fontsize=6.8)

    sub_b = sorted(rows_6b, key=lambda x: float(x["basis_drift_rad"]))
    drifts = np.array([float(x["basis_drift_rad"]) for x in sub_b])
    dc_b = np.array([float(x["Delta_C"]) for x in sub_b])
    d0_b = np.array([float(x["Delta_0"]) for x in sub_b])
    ci_low_b = np.array([float(x["ci95_low"]) for x in sub_b])

    half_width = np.maximum(0.0, dc_b - ci_low_b)

    ax_b.axhspan(-1.2, 0.0, color=PALETTE["light_gray"], alpha=0.85, zorder=0)
    ax_b.axhline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=0.9, zorder=1)

    ax_b.fill_between(
        drifts,
        ci_low_b,
        dc_b + half_width,
        color=PALETTE["blue"],
        alpha=0.18,
        zorder=2,
        label=r"$\Delta_C$ 95% CI",
    )
    ax_b.plot(
        drifts,
        dc_b,
        color=PALETTE["blue"],
        marker="o",
        markersize=3.6,
        linewidth=1.5,
        label=r"CbD excess $\Delta_C$",
        zorder=4,
    )
    ax_b.plot(
        drifts,
        d0_b,
        color=PALETTE["orange"],
        linestyle="--",
        marker="^",
        markersize=3.6,
        linewidth=1.4,
        label=r"Disturbance cost $\Delta_0$",
        zorder=3,
    )

    ax_b.set_title(r"(b) Model C: Feedback Misalignment Tolerance", loc="left")
    ax_b.set_xlabel("Descending-feedback basis drift (rad)")
    ax_b.set_ylabel(r"CbD metric value ($\Delta_C$, $\Delta_0$)")
    ax_b.set_ylim(-0.6, max(1.15, float(np.max(d0_b)) * 1.12))
    ax_b.legend(loc="upper left", fontsize=7.3)

    _save_fig(fig, out_dir, "fig2_adaptation_vs_drift")


def plot_fig3_power_and_confusion(in_dir: Path, out_dir: Path) -> None:
    rows_7a = _read_csv(in_dir / "sweep7a_power_curve.csv")
    rows_7b = _read_csv(in_dir / "sweep7b_joint_confusion.csv")

    fig, (ax_p, ax_m) = plt.subplots(
        1, 2, figsize=(7.4, 3.35), gridspec_kw={"width_ratios": [1.0, 1.32]}, constrained_layout=True
    )

    by_model: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows_7a:
        by_model[r["model"]].append(r)

    series_spec = [
        ("Model_C_QMC_LowNoise", "rate_H1_Consistent", "Model C: $H_1$ detection (TPR)", PALETTE["blue"], "o", "-"),
        ("Model_B2_WTA_SuperQ", "rate_SuperQuantum", "Model B2: Super-Q rejection", PALETTE["vermilion"], "^", "-."),
        ("Model_A_Linear", "rate_H1_Consistent", "Model A: $H_1$ false positive", PALETTE["teal"], "s", "--"),
        ("Model_B1_Adaptive", "rate_H1_Consistent", "Model B1: $H_1$ false positive", PALETTE["orange"], "D", ":"),
    ]

    ax_p.axhline(0.95, color=PALETTE["slate"], linestyle="--", linewidth=0.85, zorder=1)
    ax_p.axhline(0.05, color=PALETTE["slate"], linestyle=":", linewidth=0.85, zorder=1)

    for model_key, col_name, label, color, mk, ls in series_spec:
        sub = sorted(by_model.get(model_key, []), key=lambda x: int(x["n_trials_per_context"]))
        if not sub:
            continue
        ns = np.array([int(x["n_trials_per_context"]) for x in sub])
        rates = np.array([float(x[col_name]) for x in sub])
        ax_p.plot(
            ns,
            rates,
            color=color,
            marker=mk,
            linestyle=ls,
            markersize=4.0,
            linewidth=1.45,
            label=label,
            zorder=3,
        )

    ax_p.set_xscale("log")
    ax_p.set_ylim(-0.05, 1.07)
    ax_p.set_xlabel(r"Trials per context ($N$)")
    ax_p.set_ylabel("Classification rate")
    ax_p.set_title("(a) Lever 2 Finite-Trial Power", loc="left")
    ax_p.text(0.97, 0.91, "95% power", transform=ax_p.transAxes, ha="right", fontsize=6.9, color=PALETTE["slate"])
    ax_p.legend(loc="center right", bbox_to_anchor=(1.0, 0.50), fontsize=6.8)

    row_labels_map = {
        "True_H0_Linear": r"$H_0$: Linear (A)",
        "True_H0p_Adaptive_B1": r"$H_0'$: Adaptive (B1)",
        "True_H0p_WTA_SuperQ_B2": r"$H_0'$: WTA Super-Q (B2)",
        "True_H0p_WTA_SubTsirelson_B2": r"$H_0'$: WTA Sub-Tsir. (B2*)",
        "True_H1_SingleMode_QMC": r"$H_1$: Single-Mode QMC (C)",
    }

    col_keys = [
        "lever2_only_H1_rate",
        "pred_H0_Linear",
        "pred_H0p_Nonlinear",
        "pred_H0p_SuperQ",
        "pred_H1_QMC",
        "pred_Ambiguous",
    ]
    col_labels = [
        "L2-only\n$H_1$",
        "Joint\n$H_0$",
        "Joint\n$H_0'$ NL",
        "Joint\n$H_0'$ SQ",
        "Joint\n$H_1$",
        "Joint\nAmbig.",
    ]

    mat = np.zeros((len(rows_7b), len(col_keys)), dtype=float)
    y_labels = []
    for i, r in enumerate(rows_7b):
        y_labels.append(row_labels_map.get(r["true_hypothesis"], r["true_hypothesis"]))
        for j, ck in enumerate(col_keys):
            mat[i, j] = float(r[ck])

    cmap = LinearSegmentedColormap.from_list("pub_blue", ["#FFFFFF", "#C6DBEF", "#4292C6", "#084594"])
    ax_m.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax_m.grid(False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if val >= 0.58 else "#1A1A1A"
            weight = "bold" if val >= 0.50 else "normal"
            ax_m.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=7.6, fontweight=weight)

    ax_m.axvline(0.5, color=PALETTE["vermilion"], linewidth=1.8, linestyle="-")

    ax_m.set_xticks(np.arange(len(col_labels)))
    ax_m.set_xticklabels(col_labels, fontsize=7.2)
    ax_m.set_yticks(np.arange(len(y_labels)))
    ax_m.set_yticklabels(y_labels, fontsize=7.4)
    ax_m.set_title("(b) L2-Only vs. Joint Lever 1+2 Matrix", loc="left")

    for spine in ax_m.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.7)
        spine.set_color("#888888")

    _save_fig(fig, out_dir, "fig3_power_and_confusion")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=Path, default=Path("results_paper2"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures_paper2"))
    args = parser.parse_args()

    configure_pub_style()
    plot_fig1_visibility_cliff(args.in_dir, args.out_dir)
    plot_fig2_adaptation_vs_drift(args.in_dir, args.out_dir)
    plot_fig3_power_and_confusion(args.in_dir, args.out_dir)


if __name__ == "__main__":
    main()
