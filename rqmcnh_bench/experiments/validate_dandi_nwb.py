from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile
import numpy as np

from rqmcnh_bench.io.nwb_adapter import (
    _read_nwb_h5py_raw,
    check_sorting_collisions,
    extract_kcbs_outcomes_from_arrays,
    extract_sorkin_counts_from_arrays,
)
from rqmcnh_bench.metrics.sorkin import estimate_sorkin
from rqmcnh_bench.metrics.cbd_kcbs import estimate_cbd_kcbs
from rqmcnh_bench.metrics.fdr import benjamini_hochberg_fdr
from rqmcnh_bench.models.base import SORKIN_MASKS

MASK_KEYS = list(SORKIN_MASKS.keys())


def _two_sided_z_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def download_first_dandi_nwb(dandiset_id: str, dest_dir: Path, max_mb: float = 120.0) -> Path:
    """Download the smallest processed .nwb asset from a public DANDI Archive dandiset."""
    try:
        from dandi.dandiapi import DandiAPIClient
    except ImportError as exc:
        raise ImportError(
            "Streaming/downloading directly from DANDI requires 'dandi'. "
            "Install with: pip install 'rqmcnh-bench[dandi]' (or pass a local --nwb path)."
        ) from exc

    dest_dir.mkdir(parents=True, exist_ok=True)
    with DandiAPIClient() as client:
        ds = client.get_dandiset(dandiset_id, "draft")
        candidates = []
        for asset in ds.get_assets():
            if not asset.path.endswith(".nwb"):
                continue
            size_mb = asset.size / (1024.0 * 1024.0)
            if size_mb <= max_mb:
                candidates.append((size_mb, asset))
        if not candidates:
            raise RuntimeError(f"No .nwb assets <= {max_mb:.0f} MB found in DANDI:{dandiset_id}.")
        candidates.sort(key=lambda x: x[0])
        size_mb, best = candidates[0]
        out_path = dest_dir / Path(best.path).name
        if not out_path.exists():
            print(f"Downloading DANDI:{dandiset_id}/{best.path} ({size_mb:.1f} MB) -> {out_path} ...")
            best.download(out_path)
        return out_path


def _build_pseudo_trial_starts(
    unit_spikes: dict[int, np.ndarray],
    existing_trial_starts: np.ndarray,
    min_trials: int = 2400,
    step_s: float = 0.050,
    max_trials: int = 16000,
) -> tuple[np.ndarray, str]:
    """Use native NWB trial starts when N >= min_trials; otherwise tile non-overlapping
    pseudo-trial windows (every step_s) across the active recording span."""
    if len(existing_trial_starts) >= min_trials:
        return existing_trial_starts[:max_trials], "native_trials"

    all_t = [arr for arr in unit_spikes.values() if arr.size > 0]
    if not all_t:
        raise ValueError("NWB file contains no spike timestamps.")
    t_min = min(float(np.min(a)) for a in all_t)
    t_max = max(float(np.max(a)) for a in all_t)
    grid = np.arange(t_min + 0.5, max(t_min + 1.0, t_max - 0.5), step_s, dtype=float)
    if len(grid) > max_trials:
        grid = grid[:max_trials]
    return grid, "tiled_epochs"


def run_dandi_validation(
    nwb_path: Path,
    out_dir: Path,
    dandiset_label: str = "Local_NWB",
    win_start_ms: float = 1.0,
    win_end_ms: float = 15.0,
    block_size: int = 10,
    n_boot: int = 600,
    n_ensembles: int = 40,
    min_spikes_per_unit: int = 300,
    seed: int = 20261207,
) -> dict:
    """Execute the 4-part real-NWB surrogate-null and Kilosort collision benchmark:
      1. Real NWB 2.x ingestion & unit/electrode coordinate audit.
      2. Real Kilosort collision ('shadowing') trough audit stratified by <120 um vs >=120 um spacing.
      3. Real biological stationarity audit comparing split-half vs 4-quartile non-monotonic drift QC.
      4. Surrogate-label null calibration comparing i.i.d. vs moving-block bootstrap & BH-FDR control.
    """
    rng = np.random.default_rng(seed)
    raw = _read_nwb_h5py_raw(nwb_path)
    unit_spikes = raw["unit_spikes"]
    unit_pos = raw["unit_positions_um"]

    # Filter active units with sufficient spikes for reliable QC
    active_uids = [uid for uid in raw["unit_ids"] if len(unit_spikes.get(uid, [])) >= min_spikes_per_unit]
    if len(active_uids) < 5:
        raise ValueError(f"Need >= 5 units with >= {min_spikes_per_unit} spikes, found {len(active_uids)}.")

    trial_starts, trial_source = _build_pseudo_trial_starts(unit_spikes, raw["trial_starts"])
    n_trials_total = len(trial_starts)

    # -------------------------------------------------------------------------
    # PART 1 & 3: Surrogate-label Lever 1 Sorkin null + Split-half vs 4-quartile drift
    # -------------------------------------------------------------------------
    # Assign balanced, randomized interleaved 8-mask labels across all trials
    n_per_mask = n_trials_total // 8
    mask_labels = np.repeat(MASK_KEYS, n_per_mask)
    rng.shuffle(mask_labels)
    starts_sorkin = trial_starts[: len(mask_labels)]

    sorkin_rows = []
    pair_pvals = []
    n_split_half_flagged = 0
    n_quartile_only_flagged = 0
    n_sorkin_3sig_fp = 0
    n_pair_raw_fp = 0

    for uid in active_uids:
        counts, qc = extract_sorkin_counts_from_arrays(
            spike_times_s=unit_spikes[uid],
            trial_starts_s=starts_sorkin,
            raw_mask_labels=mask_labels,
            window_start_ms=win_start_ms,
            window_end_ms=win_end_ms,
        )
        res_iid = estimate_sorkin(counts, n_boot=n_boot, rng=rng, block_size=1)
        res_blk = estimate_sorkin(counts, n_boot=n_boot, rng=rng, block_size=block_size)

        split_flag = qc.max_abs_z_drift > 3.0
        q_only_flag = (not split_flag) and (qc.max_quartile_z_drift > 3.5)
        n_split_half_flagged += int(split_flag)
        n_quartile_only_flagged += int(q_only_flag)

        z_abc_abs = abs(res_iid.z_I_ABC) if np.isfinite(res_iid.z_I_ABC) else 0.0
        n_sorkin_3sig_fp += int(z_abc_abs > 3.0)
        n_pair_raw_fp += int(res_iid.max_z_pair > 2.81)
        pair_pvals.append(min(1.0, 3.0 * _two_sided_z_p(res_iid.max_z_pair)))

        sorkin_rows.append({
            "unit_id": uid,
            "n_spikes_total": int(len(unit_spikes[uid])),
            "mean_rate_hz": round(float(np.mean([np.mean(v) for v in counts.values()]) / ((win_end_ms - win_start_ms) * 1e-3)), 3),
            "max_z_pair": round(float(res_iid.max_z_pair), 4),
            "z_I_ABC": round(float(res_iid.z_I_ABC) if np.isfinite(res_iid.z_I_ABC) else 0.0, 4),
            "iid_ci_width": round(float(res_iid.kappa_ci95[1] - res_iid.kappa_ci95[0]) if np.all(np.isfinite(res_iid.kappa_ci95)) else np.nan, 4),
            "blk_ci_width": round(float(res_blk.kappa_ci95[1] - res_blk.kappa_ci95[0]) if np.all(np.isfinite(res_blk.kappa_ci95)) else np.nan, 4),
            "split_half_z": qc.max_abs_z_drift,
            "quartile_z": qc.max_quartile_z_drift,
            "split_half_flagged": split_flag,
            "quartile_only_flagged": q_only_flag,
        })

    pair_qvals, pair_fdr_rej = benjamini_hochberg_fdr(pair_pvals, q=0.05)
    for row, qv, rej in zip(sorkin_rows, pair_qvals, pair_fdr_rej):
        row["pair_q_fdr"] = round(float(qv), 4)
        row["pair_fdr_fp"] = bool(rej)

    # -------------------------------------------------------------------------
    # PART 2: Kilosort Collision ('Shadowing') Audit across real unit pairs
    # -------------------------------------------------------------------------
    pair_rows = []
    c_win = 1.5e-3
    f_lo, f_hi = 5.0e-3, 15.0e-3
    flank_width_ratio = (2.0 * (f_hi - f_lo)) / (2.0 * c_win)

    sample_uids = active_uids[: min(len(active_uids), 60)]
    for i in range(len(sample_uids)):
        for j in range(i + 1, len(sample_uids)):
            ua, ub = sample_uids[i], sample_uids[j]
            sa = np.sort(unit_spikes[ua])
            sb = np.sort(unit_spikes[ub])
            n_center = int(np.sum(np.searchsorted(sb, sa + c_win, side="right") - np.searchsorted(sb, sa - c_win, side="left")))
            n_pos = int(np.sum(np.searchsorted(sb, sa + f_hi, side="right") - np.searchsorted(sb, sa + f_lo, side="left")))
            n_neg = int(np.sum(np.searchsorted(sb, sa - f_lo, side="right") - np.searchsorted(sb, sa - f_hi, side="left")))
            expected = (n_pos + n_neg) / flank_width_ratio
            if expected < 10.0:
                continue
            ratio = n_center / expected
            dist_um = (
                float(np.linalg.norm(unit_pos[ua] - unit_pos[ub]))
                if (ua in unit_pos and ub in unit_pos)
                else np.nan
            )
            pair_rows.append({
                "unit_a": ua,
                "unit_b": ub,
                "distance_um": round(dist_um, 2) if np.isfinite(dist_um) else "",
                "near_pair_lt120um": bool(np.isfinite(dist_um) and dist_um < 120.0),
                "n_center": n_center,
                "expected_center": round(expected, 2),
                "ccg_trough_ratio": round(ratio, 4),
                "collision_flagged": bool(ratio < 0.50),
            })

    # -------------------------------------------------------------------------
    # PART 4: Surrogate-label Lever 2 CbD-KCBS null (i.i.d. vs block bootstrap)
    # -------------------------------------------------------------------------
    n_per_ctx = n_trials_total // 5
    ctx_labels = np.repeat(np.arange(5), n_per_ctx)
    rng.shuffle(ctx_labels)
    starts_kcbs = trial_starts[: len(ctx_labels)]

    kcbs_rows = []
    p_iid_list, p_blk_list = [], []
    n_ens_actual = min(n_ensembles, max(1, len(active_uids) // 5 * 4))

    for ens_idx in range(n_ens_actual):
        ens_uids = [int(x) for x in rng.choice(active_uids, size=5, replace=False)]
        outcomes, k_qc = extract_kcbs_outcomes_from_arrays(
            unit_spike_times={u: unit_spikes[u] for u in ens_uids},
            trial_starts_s=starts_kcbs,
            raw_context_labels=ctx_labels,
            kcbs_unit_ids=ens_uids,
            window_start_ms=win_start_ms,
            window_end_ms=win_end_ms,
            mode="first_spike_race",
            unit_positions_um=unit_pos or None,
        )
        res_iid = estimate_cbd_kcbs(outcomes, n_boot=n_boot, rng=rng, block_size=1)
        res_blk = estimate_cbd_kcbs(outcomes, n_boot=n_boot, rng=rng, block_size=block_size)
        p_iid_list.append(res_iid.p_delta_c)
        p_blk_list.append(res_blk.p_delta_c)

        kcbs_rows.append({
            "ensemble_idx": ens_idx,
            "unit_ids": ",".join(map(str, ens_uids)),
            "S_odd": round(res_iid.S_odd, 4),
            "Delta_0": round(res_iid.Delta_0, 4),
            "Delta_C": round(res_iid.Delta_C, 4),
            "iid_ci_low": round(res_iid.Delta_C_ci95[0], 4),
            "blk_ci_low": round(res_blk.Delta_C_ci95[0], 4),
            "iid_ci_width": round(res_iid.Delta_C_ci95[1] - res_iid.Delta_C_ci95[0], 4),
            "blk_ci_width": round(res_blk.Delta_C_ci95[1] - res_blk.Delta_C_ci95[0], 4),
            "iid_p_delta_c": round(res_iid.p_delta_c, 4),
            "blk_p_delta_c": round(res_blk.p_delta_c, 4),
            "iid_fp": bool(res_iid.Delta_C_ci95[0] > 0.0),
            "blk_fp": bool(res_blk.Delta_C_ci95[0] > 0.0),
            "n_collision_pairs": len(k_qc.collision_pairs_flagged),
        })

    q_iid, fdr_iid = benjamini_hochberg_fdr(p_iid_list, q=0.05)
    q_blk, fdr_blk = benjamini_hochberg_fdr(p_blk_list, q=0.05)
    for row, qi, ri, qb, rb in zip(kcbs_rows, q_iid, fdr_iid, q_blk, fdr_blk):
        row["iid_q_fdr"] = round(float(qi), 4)
        row["iid_fdr_fp"] = bool(ri)
        row["blk_q_fdr"] = round(float(qb), 4)
        row["blk_fdr_fp"] = bool(rb)

    # Save CSVs & summary JSON + LaTeX macros
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "dandi_sorkin_null.csv", sorkin_rows)
    _write_csv(out_dir / "dandi_collision_pairs.csv", pair_rows)
    _write_csv(out_dir / "dandi_kcbs_null.csv", kcbs_rows)

    near_pairs = [r for r in pair_rows if r["near_pair_lt120um"]]
    far_pairs = [r for r in pair_rows if (r["distance_um"] != "" and not r["near_pair_lt120um"])]
    near_col_rate = (sum(r["collision_flagged"] for r in near_pairs) / len(near_pairs)) if near_pairs else 0.0
    far_col_rate = (sum(r["collision_flagged"] for r in far_pairs) / len(far_pairs)) if far_pairs else 0.0

    summary = {
        "dandiset_label": dandiset_label,
        "nwb_file": nwb_path.name,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "trial_source": trial_source,
        "n_trials_total": int(n_trials_total),
        "n_units_active": len(active_uids),
        "n_split_half_flagged": n_split_half_flagged,
        "n_quartile_only_flagged": n_quartile_only_flagged,
        "sorkin_3sig_fp_rate": round(n_sorkin_3sig_fp / len(active_uids), 4),
        "pair_raw_fp_rate": round(n_pair_raw_fp / len(active_uids), 4),
        "pair_fdr_fp_rate": round(float(np.mean(pair_fdr_rej)), 4),
        "n_pairs_tested": len(pair_rows),
        "n_near_pairs_lt120um": len(near_pairs),
        "near_collision_rate": round(near_col_rate, 4),
        "n_far_pairs_ge120um": len(far_pairs),
        "far_collision_rate": round(far_col_rate, 4),
        "n_kcbs_ensembles": len(kcbs_rows),
        "kcbs_iid_fp_rate": round(float(np.mean([r["iid_fp"] for r in kcbs_rows])), 4),
        "kcbs_blk_fp_rate": round(float(np.mean([r["blk_fp"] for r in kcbs_rows])), 4),
        "kcbs_blk_fdr_fp_rate": round(float(np.mean([r["blk_fdr_fp"] for r in kcbs_rows])), 4),
        "median_kcbs_ci_ratio_blk_over_iid": round(
            float(np.median([r["blk_ci_width"] / max(r["iid_ci_width"], 1e-9) for r in kcbs_rows])), 3
        ),
    }
    (out_dir / "dandi_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export ready-to-input LaTeX macros (dandi_macros.tex)
    tex_lines = [
        "% AUTO-GENERATED BY rqmcnh_bench.experiments.validate_dandi_nwb",
        f"% Source: {dandiset_label} ({nwb_path.name}) | {summary['generated_utc']}",
        f"\\newcommand{{\\dandiDatasetLabel}}{{{dandiset_label}}}",
        f"\\newcommand{{\\dandiNUnits}}{{{summary['n_units_active']}}}",
        f"\\newcommand{{\\dandiNTrials}}{{{summary['n_trials_total']:,}}}".replace(",", "{,}"),
        f"\\newcommand{{\\dandiSplitHalfFlags}}{{{summary['n_split_half_flagged']}}}",
        f"\\newcommand{{\\dandiQuartileOnlyFlags}}{{{summary['n_quartile_only_flagged']}}}",
        f"\\newcommand{{\\dandiSorkinFpr}}{{{100.0 * summary['sorkin_3sig_fp_rate']:.1f}\\%}}",
        f"\\newcommand{{\\dandiPairRawFpr}}{{{100.0 * summary['pair_raw_fp_rate']:.1f}\\%}}",
        f"\\newcommand{{\\dandiPairFdrFpr}}{{{100.0 * summary['pair_fdr_fp_rate']:.1f}\\%}}",
        f"\\newcommand{{\\dandiNearPairs}}{{{summary['n_near_pairs_lt120um']}}}",
        f"\\newcommand{{\\dandiNearCollisionRate}}{{{100.0 * summary['near_collision_rate']:.1f}\\%}}",
        f"\\newcommand{{\\dandiFarPairs}}{{{summary['n_far_pairs_ge120um']}}}",
        f"\\newcommand{{\\dandiFarCollisionRate}}{{{100.0 * summary['far_collision_rate']:.1f}\\%}}",
        f"\\newcommand{{\\dandiKcbsEnsembles}}{{{summary['n_kcbs_ensembles']}}}",
        f"\\newcommand{{\\dandiKcbsIidFpr}}{{{100.0 * summary['kcbs_iid_fp_rate']:.1f}\\%}}",
        f"\\newcommand{{\\dandiKcbsBlkFpr}}{{{100.0 * summary['kcbs_blk_fp_rate']:.1f}\\%}}",
        f"\\newcommand{{\\dandiKcbsBlkFdrFpr}}{{{100.0 * summary['kcbs_blk_fdr_fp_rate']:.1f}\\%}}",
        f"\\newcommand{{\\dandiCiInflationRatio}}{{{summary['median_kcbs_ci_ratio_blk_over_iid']:.2f}}}",
        "",
    ]
    (out_dir / "dandi_macros.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Option 2 DANDI/NWB surrogate-null and Kilosort collision validation benchmark."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--nwb", type=Path, help="Path to a local NWB 2.x file.")
    src.add_argument("--dandiset", type=str, help="Public DANDI ID to download (e.g., 000017, 000021, 000409).")
    parser.add_argument("--cache-dir", type=Path, default=Path("data_dandi"), help="Cache folder for downloaded NWB.")
    parser.add_argument("--out-dir", type=Path, default=Path("results_paper2/dandi"))
    parser.add_argument("--win-start", type=float, default=1.0)
    parser.add_argument("--win-end", type=float, default=15.0)
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--n-ensembles", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()

    if args.dandiset:
        nwb_path = download_first_dandi_nwb(args.dandiset, args.cache_dir)
        label = f"DANDI:{args.dandiset}"
    else:
        nwb_path = args.nwb
        label = args.nwb.stem

    summary = run_dandi_validation(
        nwb_path=nwb_path,
        out_dir=args.out_dir,
        dandiset_label=label,
        win_start_ms=args.win_start,
        win_end_ms=args.win_end,
        block_size=args.block_size,
        n_boot=args.n_boot,
        n_ensembles=args.n_ensembles,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
