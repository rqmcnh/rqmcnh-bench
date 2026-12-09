from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any
import math
import numpy as np

from rqmcnh_bench.io.nwb_adapter import (
    StationarityQC,
    inspect_nwb,
    load_kcbs_from_nwb,
    load_sorkin_from_nwb,
)
from rqmcnh_bench.metrics.sorkin import SorkinResult, estimate_sorkin
from rqmcnh_bench.metrics.cbd_kcbs import CbDKCBSResult, TSIRELSON_KCBS, estimate_cbd_kcbs
from rqmcnh_bench.metrics.fdr import benjamini_hochberg_fdr
from rqmcnh_bench.experiments.sweeps_kcbs import classify_joint_model


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_to_serializable(payload), f, indent=2)


def _write_flat_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _two_sided_z_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _print_qc(label: str, qc: StationarityQC) -> None:
    print(
        f"  [QC {label}] min_trials={qc.min_trials_per_condition}, "
        f"split_half_|z|={qc.max_abs_z_drift:.2f}, quartile_|z|={qc.max_quartile_z_drift:.2f} "
        f"(worst='{qc.worst_condition}'), collisions={list(qc.collision_pairs_flagged)}"
    )
    for w in qc.warnings:
        print(f"  [WARNING] {w}")


def _cmd_inspect(args: argparse.Namespace) -> None:
    summary = inspect_nwb(args.nwb)
    print(f"NWB File   : {summary.file_path}")
    print(f"Description: {summary.session_description}")
    print(f"Units ({summary.n_units:d}) : {list(summary.unit_ids[:25])}" + (" ..." if summary.n_units > 25 else ""))
    print(f"Trials     : {summary.n_trials}")
    print(f"Columns    : {list(summary.trial_columns)}")
    if summary.sample_column_values:
        print("Sample unique trial labels:")
        for col, vals in summary.sample_column_values.items():
            print(f"  - {col}: {list(vals)}")


def _cmd_sorkin(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    unit_ids = args.unit_ids
    if not unit_ids:
        summary = inspect_nwb(args.nwb)
        unit_ids = list(summary.unit_ids)

    raw_results: list[tuple[int, SorkinResult, StationarityQC]] = []
    pair_pvals: list[float] = []

    for uid in unit_ids:
        counts, qc = load_sorkin_from_nwb(
            nwb_path=args.nwb,
            unit_id=uid,
            mask_column=args.mask_col,
            window_start_ms=args.win_start,
            window_end_ms=args.win_end,
        )
        res = estimate_sorkin(counts, n_boot=args.n_boot, rng=rng, block_size=args.block_size)
        raw_results.append((uid, res, qc))
        # Bonferroni across 3 pairs -> unit-level p-value for positive pairwise detection
        pair_pvals.append(min(1.0, 3.0 * _two_sided_z_p(res.max_z_pair)))

    # Apply BH-FDR strictly to positive pairwise detections (NOT to Sorkin |Z_ABC|>3 kill checks!)
    pair_qvals, pair_fdr_pass = benjamini_hochberg_fdr(pair_pvals, q=args.fdr_q)

    all_reports: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    print(f"=== Lever 1 Sorkin Assay ({args.nwb}) | Window [{args.win_start}, {args.win_end}] ms | block={args.block_size} ===")
    for (uid, res, qc), p_pair, q_pair, fdr_ok in zip(raw_results, pair_pvals, pair_qvals, pair_fdr_pass):
        ci_l, ci_h = res.kappa_ci95
        print(
            f"Unit {uid:4d} | maxZ_pair={res.max_z_pair:5.2f} (q_FDR={q_pair:.3f}) | "
            f"I_ABC={res.I_ABC:+.4f} (z={res.z_I_ABC:+.2f}) | kappa={res.kappa:+.4f} 95%CI=[{ci_l:+.4f}, {ci_h:+.4f}]"
        )
        _print_qc(f"Unit {uid}", qc)

        all_reports.append({
            "unit_id": uid,
            "sorkin": asdict(res),
            "pair_p_bonf": float(p_pair),
            "pair_q_fdr": float(q_pair),
            "pair_fdr_active": bool(fdr_ok),
            "qc": asdict(qc),
        })
        csv_rows.append({
            "unit_id": uid,
            "I_AB": res.I_AB,
            "I_BC": res.I_BC,
            "I_CA": res.I_CA,
            "delta_pair": res.delta_pair,
            "max_z_pair": res.max_z_pair,
            "pair_q_fdr": float(q_pair),
            "I_ABC": res.I_ABC,
            "se_I_ABC": res.se_I_ABC,
            "z_I_ABC": res.z_I_ABC,
            "kappa": res.kappa,
            "kappa_ci95_low": ci_l,
            "kappa_ci95_high": ci_h,
            "min_trials": qc.min_trials_per_condition,
            "max_drift_z": qc.max_abs_z_drift,
            "max_quartile_z": qc.max_quartile_z_drift,
        })

    if args.json_out:
        _write_json(args.json_out, {"assay": "sorkin", "nwb": str(args.nwb), "units": all_reports})
    if args.csv_out:
        _write_flat_csv(args.csv_out, csv_rows)


def _cmd_kcbs(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    dual_win = tuple(args.dual_window) if args.dual_window else None

    outcomes, qc = load_kcbs_from_nwb(
        nwb_path=args.nwb,
        kcbs_unit_ids=args.unit_ids,
        context_column=args.ctx_col,
        window_start_ms=args.win_start,
        window_end_ms=args.win_end,
        spike_threshold=args.spike_thresh,
        one_indexed_contexts=args.one_indexed,
        mode=args.mode,
        dual_window_ms=dual_win,
    )
    res: CbDKCBSResult = estimate_cbd_kcbs(outcomes, n_boot=args.n_boot, rng=rng, block_size=args.block_size)

    print(f"=== Lever 2 CbD-KCBS Assay ({args.nwb}) | Mode={args.mode} | Units {args.unit_ids} | block={args.block_size} ===")
    print(f"  S_odd   = {res.S_odd:.4f}  95%CI=[{res.S_odd_ci95[0]:.4f}, {res.S_odd_ci95[1]:.4f}] "
          f"(Classical <= 3.000, Tsirelson <= {TSIRELSON_KCBS:.4f})")
    print(f"  Delta_0 = {res.Delta_0:.4f}  95%CI=[{res.Delta_0_ci95[0]:.4f}, {res.Delta_0_ci95[1]:.4f}]")
    print(f"  Delta_C = {res.Delta_C:+.4f} 95%CI=[{res.Delta_C_ci95[0]:+.4f}, {res.Delta_C_ci95[1]:+.4f}] (p_boot={res.p_delta_c:.4f})")
    print(f"  Verdict : {res.verdict}")
    _print_qc("KCBS", qc)

    if args.json_out:
        _write_json(
            args.json_out,
            {"assay": "cbd_kcbs", "nwb": str(args.nwb), "mode": args.mode, "unit_ids": args.unit_ids, "kcbs": asdict(res), "qc": asdict(qc)},
        )


def _cmd_joint(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    nwb_kcbs = args.kcbs_nwb if args.kcbs_nwb is not None else args.nwb
    dual_win = tuple(args.dual_window) if args.dual_window else None

    s_counts, s_qc = load_sorkin_from_nwb(
        nwb_path=args.nwb,
        unit_id=args.sorkin_unit,
        mask_column=args.mask_col,
        window_start_ms=args.win_start,
        window_end_ms=args.win_end,
    )
    s_res = estimate_sorkin(s_counts, n_boot=args.n_boot, rng=rng, block_size=args.block_size)

    k_outcomes, k_qc = load_kcbs_from_nwb(
        nwb_path=nwb_kcbs,
        kcbs_unit_ids=args.kcbs_units,
        context_column=args.ctx_col,
        window_start_ms=args.win_start,
        window_end_ms=args.win_end,
        spike_threshold=args.spike_thresh,
        one_indexed_contexts=args.one_indexed,
        mode=args.mode,
        dual_window_ms=dual_win,
    )
    k_res = estimate_cbd_kcbs(k_outcomes, n_boot=args.n_boot, rng=rng, block_size=args.block_size)

    joint = classify_joint_model(
        s_res,
        k_res,
        z_crit=args.z_crit,
        kappa_tol=args.kappa_tol,
        z_pair_crit=args.z_pair_crit,
    )

    print("=== Joint Lever 1 (Sorkin) + Lever 2 (CbD-KCBS) Adjudication ===")
    print(f"  Lever 1 (Unit {args.sorkin_unit}): maxZ_pair={s_res.max_z_pair:.2f}, "
          f"kappa={s_res.kappa:+.4f}, z_ABC={s_res.z_I_ABC:+.2f}, pass={joint.lever1_sorkin_pass}")
    print(f"  Lever 2 (Units {args.kcbs_units}, mode={args.mode}): S_odd={k_res.S_odd:.4f}, "
          f"Delta_0={k_res.Delta_0:.4f}, Delta_C={k_res.Delta_C:+.4f}, p_boot={k_res.p_delta_c:.4f}, verdict={k_res.verdict}")
    print(f"  >>> JOINT VERDICT: {joint.label} <<<")
    _print_qc("Sorkin", s_qc)
    _print_qc("KCBS", k_qc)

    if args.json_out:
        _write_json(
            args.json_out,
            {
                "assay": "joint",
                "sorkin_nwb": str(args.nwb),
                "kcbs_nwb": str(nwb_kcbs),
                "mode": args.mode,
                "block_size": args.block_size,
                "sorkin": asdict(s_res),
                "kcbs": asdict(k_res),
                "joint_verdict": asdict(joint),
                "qc_sorkin": asdict(s_qc),
                "qc_kcbs": asdict(k_qc),
            },
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rqmcnh-bench",
        description="RQMCNH Falsification Toolkit: NWB Sorkin & CbD-KCBS Assay Runner",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect units and trial columns inside an NWB file.")
    p_ins.add_argument("nwb", type=Path)
    p_ins.set_defaults(func=_cmd_inspect)

    p_s = sub.add_parser("sorkin", help="Run Lever 1 Sorkin third-order interference assay.")
    p_s.add_argument("nwb", type=Path)
    p_s.add_argument("--unit-ids", type=int, nargs="*", default=[])
    p_s.add_argument("--mask-col", type=str, default="sorkin_mask")
    p_s.add_argument("--win-start", type=float, default=1.0)
    p_s.add_argument("--win-end", type=float, default=15.0)
    p_s.add_argument("--block-size", type=int, default=1, help="Moving-block bootstrap length (>=1).")
    p_s.add_argument("--fdr-q", type=float, default=0.05, help="BH-FDR threshold for positive pairwise detections.")
    p_s.add_argument("--n-boot", type=int, default=2000)
    p_s.add_argument("--seed", type=int, default=42)
    p_s.add_argument("--json-out", type=Path, default=None)
    p_s.add_argument("--csv-out", type=Path, default=None)
    p_s.set_defaults(func=_cmd_sorkin)

    p_k = sub.add_parser("kcbs", help="Run Lever 2 CbD-KCBS contextuality assay.")
    p_k.add_argument("nwb", type=Path)
    p_k.add_argument("--unit-ids", type=int, nargs="+", required=True)
    p_k.add_argument("--ctx-col", type=str, default="kcbs_context")
    p_k.add_argument("--mode", choices=("first_spike_race", "window_threshold"), default="first_spike_race")
    p_k.add_argument("--win-start", type=float, default=1.0)
    p_k.add_argument("--win-end", type=float, default=15.0)
    p_k.add_argument("--dual-window", type=float, nargs=4, default=None, metavar=("T1A", "T2A", "T1B", "T2B"))
    p_k.add_argument("--spike-thresh", type=int, default=1)
    p_k.add_argument("--one-indexed", action="store_true")
    p_k.add_argument("--block-size", type=int, default=1)
    p_k.add_argument("--n-boot", type=int, default=5000)
    p_k.add_argument("--seed", type=int, default=42)
    p_k.add_argument("--json-out", type=Path, default=None)
    p_k.set_defaults(func=_cmd_kcbs)

    p_j = sub.add_parser("joint", help="Run Joint Lever 1 + Lever 2 adjudication.")
    p_j.add_argument("nwb", type=Path)
    p_j.add_argument("--kcbs-nwb", type=Path, default=None)
    p_j.add_argument("--sorkin-unit", type=int, required=True)
    p_j.add_argument("--kcbs-units", type=int, nargs="+", required=True)
    p_j.add_argument("--mask-col", type=str, default="sorkin_mask")
    p_j.add_argument("--ctx-col", type=str, default="kcbs_context")
    p_j.add_argument("--mode", choices=("first_spike_race", "window_threshold"), default="first_spike_race")
    p_j.add_argument("--win-start", type=float, default=1.0)
    p_j.add_argument("--win-end", type=float, default=15.0)
    p_j.add_argument("--dual-window", type=float, nargs=4, default=None, metavar=("T1A", "T2A", "T1B", "T2B"))
    p_j.add_argument("--spike-thresh", type=int, default=1)
    p_j.add_argument("--one-indexed", action="store_true")
    p_j.add_argument("--block-size", type=int, default=1)
    p_j.add_argument("--z-crit", type=float, default=3.0)
    p_j.add_argument("--kappa-tol", type=float, default=0.05)
    p_j.add_argument("--z-pair-crit", type=float, default=2.81)
    p_j.add_argument("--n-boot", type=int, default=3000)
    p_j.add_argument("--seed", type=int, default=42)
    p_j.add_argument("--json-out", type=Path, default=None)
    p_j.set_defaults(func=_cmd_joint)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
