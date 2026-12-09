from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


def configure_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "stixsans",
            "font.size": 8.5,
            "axes.titlesize": 9.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.0,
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


def plot_fig_s1_calibration_envelopes(in_dir: Path, out_dir: Path) -> None:
    rows_1a = _read_csv(in_dir / "sweep1a_saturation_eps.csv")
    rows_1b = _read_csv(in_dir / "sweep1b_gain_binary_trap.csv")
    rows_2 = _read_csv(in_dir / "sweep2_recurrent_loops.csv")

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.6, 2.9), constrained_layout=True)

    obs_specs = [
        ("mean_count", r"Mean count $\hat{Y}_S$", PALETTE["blue"], "o", "-"),
        ("binary_spike", r"Binary $P(K \geq 1)$", PALETTE["vermilion"], "s", "--"),
    ]

    # --- Panel (a): Signed kappa with 95% CIs vs eps_sat ---
    by_obs_1a: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows_1a:
        by_obs_1a[r["observable"]].append(r)

    ax_a.axhline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=0.8, zorder=1)
    ax_a.axhspan(-0.01, 0.01, color=PALETTE["light_gray"], alpha=0.9, zorder=0)
    for key, label, col, mk, ls in obs_specs:
        sub = sorted(by_obs_1a[key], key=lambda x: float(x["eps_sat"]))
        x = np.array([float(r["eps_sat"]) for r in sub])
        ex_k = np.array([float(r["exact_kappa"]) for r in sub])
        emp_k = np.array([float(r["emp_kappa"]) for r in sub])
        ci_l = np.array([float(r["ci95_low"]) for r in sub])
        ci_h = np.array([float(r["ci95_high"]) for r in sub])
        mzp = np.array([float(r.get("max_z_pair", 10.0)) for r in sub])
        gate = mzp > 2.81

        ax_a.plot(x, ex_k, color=col, linestyle=ls, linewidth=1.45, zorder=3, label=label)
        if np.any(gate):
            ax_a.errorbar(
                x[gate], emp_k[gate],
                yerr=[np.maximum(0.0, emp_k[gate] - ci_l[gate]), np.maximum(0.0, ci_h[gate] - emp_k[gate])],
                fmt=mk, color=col, markersize=3.0, elinewidth=0.75, capsize=1.6, alpha=0.85, zorder=4
            )

    ax_a.set_title(r"(a) Saturation ($\epsilon_{\mathrm{sat}}$)", loc="left")
    ax_a.set_xlabel(r"Saturation parameter $\epsilon_{\mathrm{sat}}$")
    ax_a.set_ylabel(r"Signed Sorkin $\kappa$")
    ax_a.set_ylim(-0.62, 0.18)
    ax_a.legend(loc="lower left", fontsize=6.6)

    # --- Panel (b): Binary Readout Trap at eps = 0 ---
    by_obs_1b: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows_1b:
        by_obs_1b[r["observable"]].append(r)

    ax_b.axhline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=0.8, zorder=1)
    ax_b.axhspan(-0.01, 0.01, color=PALETTE["light_gray"], alpha=0.9, zorder=0)
    for key, label, col, mk, ls in obs_specs:
        sub = sorted(by_obs_1b[key], key=lambda x: float(x["gain_spikes"]))
        x = np.array([float(r["gain_spikes"]) for r in sub])
        ex_k = np.array([float(r["exact_kappa"]) for r in sub])
        emp_k = np.array([float(r["emp_kappa"]) for r in sub])
        ci_l = np.array([float(r["ci95_low"]) for r in sub])
        ci_h = np.array([float(r["ci95_high"]) for r in sub])
        mzp = np.array([float(r.get("max_z_pair", 10.0)) for r in sub])
        gate = mzp > 2.81

        ax_b.plot(x, ex_k, color=col, linestyle=ls, linewidth=1.45, zorder=3, label=label)
        if np.any(gate):
            ax_b.errorbar(
                x[gate], emp_k[gate],
                yerr=[np.maximum(0.0, emp_k[gate] - ci_l[gate]), np.maximum(0.0, ci_h[gate] - emp_k[gate])],
                fmt=mk, color=col, markersize=3.0, elinewidth=0.75, capsize=1.6, alpha=0.85, zorder=4
            )

    ax_b.set_title(r"(b) Binary Readout Trap ($\epsilon=0$)", loc="left")
    ax_b.set_xlabel("Evoked gain $G$ (spikes/trial)")
    ax_b.set_ylim(-0.62, 0.22)
    ax_b.legend(loc="lower left", fontsize=6.6)

    # --- Panel (c): Recurrent Loop Leakage ---
    sub_2 = sorted(rows_2, key=lambda x: float(x["eta_loop"]))
    etas = np.array([float(r["eta_loop"]) for r in sub_2])
    ex_k = np.array([float(r["exact_kappa"]) for r in sub_2])
    fit_k = np.array([float(r["fit_kappa"]) for r in sub_2])
    emp_k = np.array([float(r["emp_kappa"]) for r in sub_2])
    ci_l = np.array([float(r["ci95_low"]) for r in sub_2])
    ci_h = np.array([float(r["ci95_high"]) for r in sub_2])
    c1 = float(sub_2[0]["fit_c1"])
    c2 = float(sub_2[0]["fit_c2"])

    ax_c.axhline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=0.8, zorder=1)
    ax_c.plot(etas, ex_k, color=PALETTE["teal"], linewidth=1.5, label="Exact Model C", zorder=3)
    ax_c.plot(
        etas,
        fit_k,
        color=PALETTE["orange"],
        linestyle="--",
        linewidth=1.3,
        label=rf"${c1:.2f}\eta + {c2:.2f}\eta^2$",
        zorder=4,
    )
    ax_c.errorbar(
        etas,
        emp_k,
        yerr=[np.maximum(0.0, emp_k - ci_l), np.maximum(0.0, ci_h - emp_k)],
        fmt="o",
        color=PALETTE["blue"],
        markersize=3.0,
        elinewidth=0.8,
        capsize=1.6,
        label="MC 95% CI",
        zorder=5,
    )
    ax_c.set_title(r"(c) Recurrent Loop Leakage ($\eta$)", loc="left")
    ax_c.set_xlabel(r"Loop scattering weight $\eta_{\mathrm{loop}}$")
    ax_c.set_ylabel(r"Signed Sorkin $\kappa$")
    ax_c.legend(loc="upper left", fontsize=6.5)

    _save_fig(fig, out_dir, "fig_s1_saturation_and_loops")


def plot_fig_s2_dephasing_snr(in_dir: Path, out_dir: Path) -> None:
    rows = sorted(_read_csv(in_dir / "sweep3_dephasing_snr.csv"), key=lambda x: float(x["gamma_per_ms"]))
    gammas = np.array([float(r["gamma_per_ms"]) for r in rows])
    ex_delta = np.array([float(r["exact_delta_pair"]) for r in rows])
    p05_delta = np.array([float(r["p05_delta_pair"]) for r in rows])
    p95_delta = np.array([float(r["p95_delta_pair"]) for r in rows])
    det_rate = np.array([float(r["pair_detection_rate"]) for r in rows])
    mean_z = np.array([float(r["mean_z_I_ABC"]) for r in rows])
    std_z = np.array([float(r["std_z_I_ABC"]) for r in rows])
    false_rej = np.array([float(r["sorkin_false_reject_rate"]) for r in rows])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 3.15), constrained_layout=True)

    ax_a.axhline(0.95, color=PALETTE["slate"], linestyle="--", linewidth=0.85, zorder=1)
    ax_a.plot(
        gammas,
        det_rate,
        color=PALETTE["blue"],
        marker="o",
        markersize=3.6,
        linewidth=1.5,
        label=r"Pairwise detection ($1 - \mathrm{FNR}$)",
        zorder=4,
    )

    norm_scale = max(float(ex_delta[0]), 1e-9)
    ax_a.fill_between(
        gammas,
        p05_delta / norm_scale,
        p95_delta / norm_scale,
        color=PALETTE["teal"],
        alpha=0.18,
        zorder=2,
        label=r"$\delta_{\mathrm{pair}}$ 5–95% band (norm.)",
    )
    ax_a.plot(
        gammas,
        ex_delta / norm_scale,
        color=PALETTE["teal"],
        linestyle="--",
        linewidth=1.3,
        label=r"Exact $e^{-\gamma T}$ decay",
        zorder=3,
    )

    ax_a.set_title("(a) Pairwise Interference SNR Floor", loc="left")
    ax_a.set_xlabel(r"Dephasing rate $\gamma$ ($\mathrm{ms}^{-1}$, $T = 15\ \mathrm{ms}$)")
    ax_a.set_ylabel("Detection rate / Normalized amplitude")
    ax_a.set_ylim(-0.05, 1.08)
    ax_a.legend(loc="upper right", fontsize=6.9)

    ax_b.axhspan(-1.0, 1.0, color=PALETTE["light_gray"], alpha=0.85, zorder=0, label=r"Null $\mathcal{N}(0,1)$ $\pm 1\sigma$")
    ax_b.axhline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=0.85, zorder=1)
    ax_b.errorbar(
        gammas,
        mean_z,
        yerr=std_z,
        fmt="o-",
        color=PALETTE["blue"],
        markersize=3.5,
        elinewidth=0.9,
        capsize=2.0,
        linewidth=1.3,
        label=r"Empirical $Z_{ABC}$ (mean $\pm$ SD)",
        zorder=4,
    )
    ax_b.plot(
        gammas,
        false_rej,
        color=PALETTE["vermilion"],
        linestyle="-.",
        marker="^",
        markersize=3.4,
        linewidth=1.2,
        label=r"False reject rate ($|Z_{ABC}| > 3$)",
        zorder=3,
    )

    ax_b.set_title(r"(b) Born-Rule Invariance Under Dephasing", loc="left")
    ax_b.set_xlabel(r"Dephasing rate $\gamma$ ($\mathrm{ms}^{-1}$)")
    ax_b.set_ylabel(r"Sorkin $Z_{ABC}$ / False-reject rate")
    ax_b.set_ylim(-2.2, 2.2)
    ax_b.legend(loc="upper right", fontsize=6.9)

    _save_fig(fig, out_dir, "fig_s2_dephasing_snr")


def plot_fig_s3_roc_power(in_dir: Path, out_dir: Path) -> None:
    rows_strong = sorted(
        _read_csv(in_dir / "sweep4a_roc_power_summary.csv"),
        key=lambda x: int(x["n_trials_per_condition"]),
    )
    weak_sum_path = in_dir / "sweep4d_weak_roc_summary.csv"
    weak_roc_path = in_dir / "sweep4e_weak_roc_curves.csv"
    has_weak = weak_sum_path.exists() and weak_roc_path.exists()

    rows_roc = _read_csv(weak_roc_path if has_weak else (in_dir / "sweep4b_roc_curves.csv"))

    fig, (ax_r, ax_p) = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)

    by_n: dict[int, list[dict[str, str]]] = defaultdict(list)
    for r in rows_roc:
        by_n[int(r["n_trials_per_condition"])].append(r)

    n_vals = sorted(by_n.keys())
    colors = [
        PALETTE["slate"],
        PALETTE["orange"],
        PALETTE["vermilion"],
        PALETTE["teal"],
        PALETTE["blue"],
    ]

    ax_r.plot([0.0, 1.0], [0.0, 1.0], color="#AAAAAA", linestyle=":", linewidth=1.0, zorder=1)
    ax_r.axvline(0.05, color=PALETTE["slate"], linestyle="--", linewidth=0.85, zorder=1)

    for idx, n_tr in enumerate(n_vals):
        sub = sorted(by_n[n_tr], key=lambda x: float(x["fpr"]))
        fpr = np.array([float(r["fpr"]) for r in sub])
        tpr = np.array([float(r["tpr"]) for r in sub])
        auc = float(sub[0]["roc_auc"])
        col = colors[idx % len(colors)]
        ax_r.plot(
            fpr,
            tpr,
            color=col,
            linewidth=1.45,
            label=rf"$N={n_tr:,}$ (AUC={auc:.2f})",
            zorder=3,
        )

    title_a = r"(a) ROC Curves (Weak Passive $H_0'$ vs. $H_1$)" if has_weak else r"(a) ROC Curves ($H_0'$ vs. $H_1$, LHS Phases)"
    ax_r.set_title(title_a, loc="left")
    ax_r.set_xlabel("False-positive rate (Model C rejected)")
    ax_r.set_ylabel("True-positive rate (Model B detected)")
    ax_r.set_xlim(-0.02, 1.02)
    ax_r.set_ylim(-0.02, 1.04)
    ax_r.text(0.07, 0.08, "5% FPR", fontsize=6.9, color=PALETTE["slate"], rotation=90, va="bottom")
    ax_r.legend(loc="lower right", fontsize=6.7)

    # Panel (b): Compare Strong vs Weak Nonlinear Model B power curves
    ns_s = np.array([int(r["n_trials_per_condition"]) for r in rows_strong])
    tpr_s = np.array([float(r["tpr_at_05fpr"]) for r in rows_strong])
    fpr_s = np.array([float(r["fpr_fixed_3sigma"]) for r in rows_strong])

    ax_p.axhline(0.95, color=PALETTE["slate"], linestyle="--", linewidth=0.85, zorder=1)
    ax_p.axhline(0.05, color=PALETTE["slate"], linestyle=":", linewidth=0.85, zorder=1)

    ax_p.plot(ns_s, tpr_s, color=PALETTE["blue"], marker="o", markersize=3.8, linewidth=1.45, label=r"Strong $H_0'$: TPR@5%FPR ($|\kappa|\!\approx\!0.6$)", zorder=4)
    if has_weak:
        rows_weak = sorted(_read_csv(weak_sum_path), key=lambda x: int(x["n_trials_per_condition"]))
        ns_w = np.array([int(r["n_trials_per_condition"]) for r in rows_weak])
        auc_w = np.array([float(r["roc_auc"]) for r in rows_weak])
        tpr_w = np.array([float(r["tpr_at_05fpr"]) for r in rows_weak])
        tpr_w3 = np.array([float(r["tpr_fixed_3sigma"]) for r in rows_weak])
        ax_p.plot(ns_w, auc_w, color=PALETTE["sky"], marker="^", markersize=3.8, linestyle="-.", linewidth=1.35, label=r"Weak $H_0'$: ROC AUC ($|\kappa|\!\approx\!0.1$)", zorder=3)
        ax_p.plot(ns_w, tpr_w, color=PALETTE["teal"], marker="s", markersize=3.8, linestyle="--", linewidth=1.5, label=r"Weak $H_0'$: TPR@5%FPR", zorder=4)
        ax_p.plot(ns_w, tpr_w3, color=PALETTE["orange"], marker="D", markersize=3.4, linestyle=":", linewidth=1.35, label=r"Weak $H_0'$: TPR ($|Z_{ABC}|>3$)", zorder=3)
    if has_weak:
        ns_fpr = np.concatenate([ns_s, [int(rows_weak[-1]["n_trials_per_condition"])]]) if int(rows_weak[-1]["n_trials_per_condition"]) > int(ns_s[-1]) else ns_s
        fpr_ext = np.concatenate([fpr_s, [float(rows_weak[-1]["fpr_fixed_3sigma"])]]) if len(ns_fpr) > len(fpr_s) else fpr_s
        ax_p.plot(ns_fpr, fpr_ext, color=PALETTE["vermilion"], marker="v", markersize=3.4, linestyle=":", linewidth=1.3, label=r"Model C: FPR ($|Z_{ABC}|>3$)", zorder=3)
    else:
        ax_p.plot(ns_s, fpr_s, color=PALETTE["vermilion"], marker="v", markersize=3.4, linestyle=":", linewidth=1.3, label=r"Model C: FPR ($|Z_{ABC}|>3$)", zorder=3)

    ax_p.set_xscale("log")
    ax_p.set_ylim(-0.05, 1.07)
    ax_p.set_xlabel(r"Trials per condition ($N$; total $= 8N$)")
    ax_p.set_ylabel("Classification metric")
    ax_p.set_title("(b) Strong vs. Weak Nonlinear Power", loc="left")
    ax_p.text(0.97, 0.91, "95% power", transform=ax_p.transAxes, ha="right", fontsize=6.9, color=PALETTE["slate"])
    ax_p.legend(loc="center right", bbox_to_anchor=(1.0, 0.38), fontsize=6.4)

    _save_fig(fig, out_dir, "fig_s3_roc_power")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=Path, default=Path("results_sorkin"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures_sorkin"))
    args = parser.parse_args()

    configure_pub_style()
    plot_fig_s1_calibration_envelopes(args.in_dir, args.out_dir)
    plot_fig_s2_dephasing_snr(args.in_dir, args.out_dir)
    plot_fig_s3_roc_power(args.in_dir, args.out_dir)


if __name__ == "__main__":
    main()
