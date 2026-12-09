from __future__ import annotations

import argparse
import csv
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
    "slate": "#4D4D4D",
    "light_gray": "#EFEFEF",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_dandi_validation_figure(in_dir: Path, out_dir: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "stixsans",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.alpha": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    s_rows = _read_csv(in_dir / "dandi_sorkin_null.csv")
    c_rows = _read_csv(in_dir / "dandi_collision_pairs.csv")
    k_rows = _read_csv(in_dir / "dandi_kcbs_null.csv")

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.6, 2.85), constrained_layout=True)

    # Panel (a): Kilosort Collision Trough Ratio vs Inter-Electrode Distance
    dists = np.array([float(r["distance_um"]) for r in c_rows if r["distance_um"] != ""])
    ratios = np.array([float(r["ccg_trough_ratio"]) for r in c_rows if r["distance_um"] != ""])
    if len(dists) > 0:
        near = dists < 120.0
        ax_a.axvspan(0, 120.0, color="#FFF2E0", alpha=0.65, zorder=0)
        ax_a.axvline(120.0, color=PALETTE["vermilion"], linestyle="--", linewidth=0.95, zorder=1)
        ax_a.axhline(0.50, color=PALETTE["slate"], linestyle=":", linewidth=0.95, zorder=1)
        ax_a.scatter(dists[near], ratios[near], s=14, color=PALETTE["vermilion"], alpha=0.75, label=r"$<120\ \mu\mathrm{m}$")
        ax_a.scatter(dists[~near], ratios[~near], s=14, color=PALETTE["blue"], alpha=0.55, label=r"$\geq 120\ \mu\mathrm{m}$")
        ax_a.legend(loc="lower right", fontsize=6.6)
    ax_a.set_title("(a) Sorting Collision Audit", loc="left")
    ax_a.set_xlabel(r"Inter-unit distance ($\mu\mathrm{m}$)")
    ax_a.set_ylabel("Zero-lag / flank CCG ratio")

    # Panel (b): Split-Half vs 4-Quartile Non-Monotonic Drift QC
    zh = np.array([float(r["split_half_z"]) for r in s_rows])
    zq = np.array([float(r["quartile_z"]) for r in s_rows])
    q_only = (zh <= 3.0) & (zq > 3.5)
    ax_b.axvline(3.0, color=PALETTE["slate"], linestyle="--", linewidth=0.9)
    ax_b.axhline(3.5, color=PALETTE["vermilion"], linestyle="-.", linewidth=0.9)
    ax_b.scatter(zh[~q_only], zq[~q_only], s=14, color=PALETTE["blue"], alpha=0.65, label="Consistent QC")
    if np.any(q_only):
        ax_b.scatter(zh[q_only], zq[q_only], s=22, marker="^", color=PALETTE["vermilion"], label="Caught by 4-quartile only")
    ax_b.set_title("(b) Drift QC: Split-Half vs. Quartile", loc="left")
    ax_b.set_xlabel(r"Split-half $|z_{\mathrm{drift}}|$")
    ax_b.set_ylabel(r"4-quartile max $|z|$")
    ax_b.legend(loc="upper left", fontsize=6.4)

    # Panel (c): Surrogate-Label Null Z_ABC & CbD Delta_C Distribution
    z_abc = np.array([float(r["z_I_ABC"]) for r in s_rows])
    dc_vals = np.array([float(r["Delta_C"]) for r in k_rows])
    ax_c.axvline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=0.85)
    ax_c.hist(z_abc, bins=15, density=True, alpha=0.55, color=PALETTE["blue"], label=r"Surrogate $Z_{ABC}$")
    xs = np.linspace(-3.5, 3.5, 120)
    ax_c.plot(xs, np.exp(-0.5 * xs ** 2) / np.sqrt(2.0 * np.pi), color=PALETTE["slate"], linewidth=1.2, label=r"$\mathcal{N}(0,1)$")
    ax_c.set_title("(c) Real-NWB Surrogate Null", loc="left")
    ax_c.set_xlabel(r"Surrogate Sorkin $Z_{ABC}$")
    ax_c.set_ylabel("Density")
    ax_c.text(
        0.04, 0.92,
        rf"KCBS $\Delta_C$ med={np.median(dc_vals):+.2f}" + "\n" + rf"Block FDR FP={100*np.mean([r['blk_fdr_fp']=='True' for r in k_rows]):.1f}%",
        transform=ax_c.transAxes, va="top", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
    )
    ax_c.legend(loc="upper right", fontsize=6.5)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig4_dandi_validation.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig4_dandi_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=Path, default=Path("results_paper2/dandi"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures_paper2"))
    args = parser.parse_args()
    plot_dandi_validation_figure(args.in_dir, args.out_dir)


if __name__ == "__main__":
    main()
