from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required sweep CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _as_bool(raw: str) -> bool:
    return raw.strip().lower() in {"true", "1", "yes"}


def _fmt_int_tex(val: int) -> str:
    return f"{val:,}".replace(",", "{,}")


def _fmt_pct_tex(rate: float, decimals: int = 1) -> str:
    return f"{100.0 * rate:.{decimals}f}\\%"


def _fmt_float(val: float, decimals: int = 3) -> str:
    return f"{val:.{decimals}f}"


def _fmt_term_coeff(val: float, decimals: int = 3, wrap_negative: bool = False) -> str:
    s = f"{val:.{decimals}f}"
    if wrap_negative and val < 0.0:
        return f"({s})"
    return s


def _interp_crossing(
    xs: list[float],
    ys: list[float],
    target: float,
    direction: str = "up",
) -> float | None:
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = ys[i], ys[i + 1]
        crossed = (
            (y0 <= target <= y1) if direction == "up" else (y0 >= target >= y1)
        )
        if crossed and y1 != y0:
            frac = (target - y0) / (y1 - y0)
            return x0 + frac * (x1 - x0)
    return None


def _nearest_row(rows: list[dict[str, str]], col: str, target: float) -> tuple[dict[str, str], bool]:
    best = min(rows, key=lambda r: abs(float(r[col]) - target))
    is_exact = abs(float(best[col]) - target) < 1e-9
    return best, is_exact


def _parse_sweep_1(sorkin_dir: Path) -> dict[str, str]:
    rows_1a = _read_csv(sorkin_dir / "sweep1a_saturation_eps.csv")
    rows_1b = _read_csv(sorkin_dir / "sweep1b_gain_binary_trap.csv")

    mean_1a = sorted(
        [r for r in rows_1a if r["observable"] == "mean_count"],
        key=lambda r: float(r["eps_sat"]),
    )
    eps_xs = [float(r["eps_sat"]) for r in mean_1a]
    eps_ys = [float(r["exact_abs_kappa"]) for r in mean_1a]
    eps_crit = _interp_crossing(eps_xs, eps_ys, target=0.01, direction="up")
    eps_crit_tex = _fmt_float(eps_crit, 3) if eps_crit is not None else f">{eps_xs[-1]:.2f}"

    mean_1b = [r for r in rows_1b if r["observable"] == "mean_count"]
    max_mean_kappa = max(abs(float(r["emp_kappa"])) for r in mean_1b)

    bin_1b = sorted(
        [r for r in rows_1b if r["observable"] == "binary_spike"],
        key=lambda r: float(r["gain_spikes"]),
    )
    g_xs = [float(r["gain_spikes"]) for r in bin_1b]
    g_ys = [float(r["exact_abs_kappa"]) for r in bin_1b]
    g_crit = _interp_crossing(g_xs, g_ys, target=0.01, direction="up")
    if g_crit is not None:
        g_crit_tex = _fmt_float(g_crit, 2)
    elif g_ys[0] >= 0.01:
        g_crit_tex = f"<{g_xs[0]:.2f}"
    else:
        g_crit_tex = f">{g_xs[-1]:.2f}"

    kappa_bin_max = g_ys[-1]

    return {
        "resEpsCrit": eps_crit_tex,
        "resKappaMeanMax": _fmt_float(max_mean_kappa, 4),
        "resGainBinaryCrit": g_crit_tex,
        "resKappaBinaryMax": _fmt_float(kappa_bin_max, 3),
    }


def _parse_sweep_2(sorkin_dir: Path) -> dict[str, str]:
    rows = sorted(
        _read_csv(sorkin_dir / "sweep2_recurrent_loops.csv"),
        key=lambda r: float(r["eta_loop"]),
    )
    c1 = float(rows[0]["fit_c1"])
    c2 = float(rows[0]["fit_c2"])

    etas = [float(r["eta_loop"]) for r in rows]
    abs_kappas = [abs(float(r["exact_kappa"])) for r in rows]
    eta_crit = _interp_crossing(etas, abs_kappas, target=0.01, direction="up")
    eta_crit_tex = _fmt_float(eta_crit, 3) if eta_crit is not None else f">{etas[-1]:.2f}"

    return {
        "resLoopCOne": _fmt_term_coeff(c1, decimals=3, wrap_negative=False),
        "resLoopCTwo": _fmt_term_coeff(c2, decimals=3, wrap_negative=True),
        "resEtaCrit": eta_crit_tex,
        "resKappaEtaMax": _fmt_float(abs_kappas[-1], 3),
    }


def _parse_sweep_3(sorkin_dir: Path) -> dict[str, str]:
    rows = sorted(
        _read_csv(sorkin_dir / "sweep3_dephasing_snr.csv"),
        key=lambda r: float(r["gamma_per_ms"]),
    )
    gammas = [float(r["gamma_per_ms"]) for r in rows]
    det_rates = [float(r["pair_detection_rate"]) for r in rows]

    gamma_95 = _interp_crossing(gammas, det_rates, target=0.95, direction="down")
    if gamma_95 is not None:
        gamma_95_tex = _fmt_float(gamma_95, 3)
    else:
        above = [g for g, d in zip(gammas, det_rates) if d >= 0.95]
        gamma_95_tex = _fmt_float(max(above), 3) if above else f"<{gammas[0]:.3f}"

    max_abs_mean_z = max(abs(float(r["mean_z_I_ABC"])) for r in rows)
    stds = [float(r["std_z_I_ABC"]) for r in rows]
    max_false_rej = max(float(r["sorkin_false_reject_rate"]) for r in rows)

    return {
        "resGammaPairNinetyFive": gamma_95_tex,
        "resZAbcMeanMax": _fmt_float(max_abs_mean_z, 2),
        "resZAbcStdRange": f"[{min(stds):.2f}, {max(stds):.2f}]",
        "resSorkinFalseRejMax": _fmt_pct_tex(max_false_rej, decimals=1),
    }


def _parse_sweep_4(sorkin_dir: Path, warnings: list[str]) -> dict[str, str]:
    rows = sorted(
        _read_csv(sorkin_dir / "sweep4a_roc_power_summary.csv"),
        key=lambda r: int(r["n_trials_per_condition"]),
    )

    row_small, ok_small = _nearest_row(rows, "n_trials_per_condition", 300)
    row_mid, ok_mid = _nearest_row(rows, "n_trials_per_condition", 3_000)
    row_high, ok_high = _nearest_row(rows, "n_trials_per_condition", 10_000)

    for target, row, ok in ((300, row_small, ok_small), (3_000, row_mid, ok_mid), (10_000, row_high, ok_high)):
        if not ok:
            warnings.append(
                f"Sweep 4: exact N={target} not in grid (likely --fast run); "
                f"substituted nearest N={row['n_trials_per_condition']}."
            )

    qualifying = [int(r["n_trials_per_condition"]) for r in rows if float(r["tpr_at_05fpr"]) >= 0.95]
    if qualifying:
        min_n_tex = _fmt_int_tex(min(qualifying))
    else:
        max_n = int(rows[-1]["n_trials_per_condition"])
        min_n_tex = f">{_fmt_int_tex(max_n)}"

    max_fpr_3sig = max(float(r["fpr_fixed_3sigma"]) for r in rows)

    out = {
        "resRocAucSmallN": _fmt_float(float(row_small["roc_auc"]), 3),
        "resRocAucMidN": _fmt_float(float(row_mid["roc_auc"]), 3),
        "resRocAucHighN": _fmt_float(float(row_high["roc_auc"]), 3),
        "resTprFiveFprHighN": _fmt_pct_tex(float(row_high["tpr_at_05fpr"]), decimals=1),
        "resMinNSorkin": min_n_tex,
        "resFprThreeSigMax": _fmt_pct_tex(max_fpr_3sig, decimals=1),
    }

    weak_path = sorkin_dir / "sweep4d_weak_roc_summary.csv"
    if weak_path.exists():
        w_rows = sorted(_read_csv(weak_path), key=lambda r: int(r["n_trials_per_condition"]))
        w_300, _ = _nearest_row(w_rows, "n_trials_per_condition", 300)
        w_3k, _ = _nearest_row(w_rows, "n_trials_per_condition", 3_000)
        w_10k, _ = _nearest_row(w_rows, "n_trials_per_condition", 10_000)
        w_qual = [int(r["n_trials_per_condition"]) for r in w_rows if float(r["tpr_at_05fpr"]) >= 0.95]
        out.update({
            "resWeakKappaMed": _fmt_float(float(w_10k["median_abs_kappa_B"]), 3),
            "resWeakAucSmallN": _fmt_float(float(w_300["roc_auc"]), 3),
            "resWeakAucMidN": _fmt_float(float(w_3k["roc_auc"]), 3),
            "resWeakTprMidN": _fmt_pct_tex(float(w_3k["tpr_at_05fpr"]), decimals=1),
            "resWeakAucHighN": _fmt_float(float(w_10k["roc_auc"]), 3),
            "resWeakTprHighN": _fmt_pct_tex(float(w_10k["tpr_at_05fpr"]), decimals=1),
            "resWeakMinNSorkin": _fmt_int_tex(min(w_qual)) if w_qual else f">{_fmt_int_tex(int(w_rows[-1]['n_trials_per_condition']))}",
        })

    ref_path = sorkin_dir / "sweep4c_refractory_bursting.csv"
    if ref_path.exists():
        r_by = {r["regime"]: r for r in _read_csv(ref_path)}
        out.update({
            "resBurstFano": _fmt_float(float(r_by["Bursting_Overdisp"]["mean_fano"]), 2),
            "resBurstZStd": _fmt_float(float(r_by["Bursting_Overdisp"]["std_z_ABC"]), 2),
            "resBurstFalseRej": _fmt_pct_tex(float(r_by["Bursting_Overdisp"]["false_reject_3sig"]), decimals=1),
            "resRefLowKappa": _fmt_float(abs(float(r_by["Refractory_LowGain"]["mean_kappa"])), 3),
            "resRefLowFalseRej": _fmt_pct_tex(float(r_by["Refractory_LowGain"]["false_reject_3sig"]), decimals=1),
            "resRefHighKappa": _fmt_float(abs(float(r_by["Refractory_HighGain"]["mean_kappa"])), 3),
            "resRefHighFalseRej": _fmt_pct_tex(float(r_by["Refractory_HighGain"]["false_reject_3sig"]), decimals=1),
        })
    return out


def _parse_sweep_5(kcbs_dir: Path) -> dict[str, str]:
    rows = _read_csv(kcbs_dir / "sweep5_visibility_cliff.csv")

    def _zero_crossing_gamma(mode: str) -> str:
        sub = sorted(
            [r for r in rows if r["dephase_mode"] == mode and abs(float(r["p_dark"])) < 1e-12],
            key=lambda r: float(r["gamma_per_ms"]),
        )
        gs = [float(r["gamma_per_ms"]) for r in sub]
        dcs = [float(r["emp_Delta_C"]) for r in sub]
        cross = _interp_crossing(gs, dcs, target=0.0, direction="down")
        return _fmt_float(cross, 4) if cross is not None else f">{gs[-1]:.4f}"

    five_zero = sorted(
        [r for r in rows if r["dephase_mode"] == "physical_5mode" and abs(float(r["p_dark"])) < 1e-12],
        key=lambda r: float(r["gamma_per_ms"]),
    )
    peak_dc = float(five_zero[0]["emp_Delta_C"])

    min_gamma = min(float(r["gamma_per_ms"]) for r in rows if r["dephase_mode"] == "physical_5mode")
    five_at_min_g = [
        r for r in rows
        if r["dephase_mode"] == "physical_5mode" and abs(float(r["gamma_per_ms"]) - min_gamma) < 1e-12
    ]
    surviving_pdark = [float(r["p_dark"]) for r in five_at_min_g if float(r["ci95_low"]) > 0.0]
    max_pdark = max(surviving_pdark) if surviving_pdark else 0.0

    return {
        "resDeltaCPeakEmp": _fmt_float(peak_dc, 4),
        "resGammaCliffFiveEmp": _zero_crossing_gamma("physical_5mode"),
        "resGammaCliffThreeEmp": _zero_crossing_gamma("subspace_3mode"),
        "resPDarkMaxFive": _fmt_float(max_pdark, 2),
    }


def _parse_sweep_6(kcbs_dir: Path) -> dict[str, str]:
    rows_6a = _read_csv(kcbs_dir / "sweep6a_adaptation_rejection.csv")
    rows_6b = sorted(
        _read_csv(kcbs_dir / "sweep6b_basis_drift.csv"),
        key=lambda r: float(r["basis_drift_rad"]),
    )

    base_tonic = min(float(r["w_adapt_tonic"]) for r in rows_6a)
    base_fp_w = [
        float(r["w_inhib_spike"])
        for r in rows_6a
        if abs(float(r["w_adapt_tonic"]) - base_tonic) < 1e-12 and _as_bool(r["naive_false_positive"])
    ]
    all_fp_w = [float(r["w_inhib_spike"]) for r in rows_6a if _as_bool(r["naive_false_positive"])]
    if base_fp_w:
        w_naive_tex = _fmt_float(min(base_fp_w), 2)
    elif all_fp_w:
        w_naive_tex = _fmt_float(min(all_fp_w), 2)
    else:
        max_w = max(float(r["w_inhib_spike"]) for r in rows_6a)
        w_naive_tex = f">{max_w:.2f}"

    max_naive_excess = max(float(r["naive_excess"]) for r in rows_6a)
    max_b1_delta_c = max(float(r["Delta_C"]) for r in rows_6a)
    cbd_fp_count = sum(1 for r in rows_6a if _as_bool(r["cbd_false_positive"]))

    retained = [r for r in rows_6b if _as_bool(r["retained_h1"])]
    if retained:
        best_drift_row = retained[-1]
        drift_max_tex = _fmt_float(float(best_drift_row["basis_drift_rad"]), 3)
        drift_d0_tex = _fmt_float(float(best_drift_row["Delta_0"]), 3)
    else:
        drift_max_tex = "0.000"
        drift_d0_tex = "0.000"

    return {
        "resWInhibNaiveFp": w_naive_tex,
        "resNaiveExcessMax": _fmt_float(max_naive_excess, 2),
        "resCbdBOneMaxDeltaC": _fmt_float(max_b1_delta_c, 2),
        "resCbdBOneFpCount": str(cbd_fp_count),
        "resDriftMaxRad": drift_max_tex,
        "resDriftDeltaZeroAtMax": drift_d0_tex,
    }


def _parse_sweep_7(kcbs_dir: Path) -> dict[str, str]:
    rows_7a = _read_csv(kcbs_dir / "sweep7a_power_curve.csv")
    rows_7b = _read_csv(kcbs_dir / "sweep7b_joint_confusion.csv")

    def _min_n_for_rate(model_name: str, rate_col: str, thresh: float = 0.95) -> str:
        sub = sorted(
            [r for r in rows_7a if r["model"] == model_name],
            key=lambda r: int(r["n_trials_per_context"]),
        )
        ok = [int(r["n_trials_per_context"]) for r in sub if float(r[rate_col]) >= thresh]
        if ok:
            return _fmt_int_tex(min(ok))
        return f">{_fmt_int_tex(int(sub[-1]['n_trials_per_context']))}"

    by_true = {r["true_hypothesis"]: r for r in rows_7b}

    def _joint_pct(true_hyp: str, col: str) -> str:
        return _fmt_pct_tex(float(by_true[true_hyp][col]), decimals=1)

    return {
        "resMinNKcbs": _min_n_for_rate("Model_C_QMC_LowNoise", "rate_H1_Consistent"),
        "resMinNBTwoSuperQ": _min_n_for_rate("Model_B2_WTA_SuperQ", "rate_SuperQuantum"),
        "resJointHZeroAcc": _joint_pct("True_H0_Linear", "pred_H0_Linear"),
        "resJointBOneAcc": _joint_pct("True_H0p_Adaptive_B1", "pred_H0p_Nonlinear"),
        "resJointBTwoSuperQAcc": _joint_pct("True_H0p_WTA_SuperQ_B2", "pred_H0p_SuperQ"),
        "resJointLTwoSubTsir": _joint_pct("True_H0p_WTA_SubTsirelson_B2", "lever2_only_H1_rate"),
        "resJointSubTsirToHOne": _joint_pct("True_H0p_WTA_SubTsirelson_B2", "pred_H1_QMC"),
        "resJointSubTsirToNL": _joint_pct("True_H0p_WTA_SubTsirelson_B2", "pred_H0p_Nonlinear"),
        "resJointHOneAcc": _joint_pct("True_H1_SingleMode_QMC", "pred_H1_QMC"),
    }


def render_latex_macros(
    sections: Iterable[tuple[str, dict[str, str]]],
    sorkin_dir: Path,
    kcbs_dir: Path,
) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "% =============================================================================",
        "% AUTO-GENERATED BY rqmcnh_bench.plotting.export_latex_macros — DO NOT EDIT",
        f"% Generated : {timestamp}",
        f"% Sorkin CSV: {sorkin_dir}",
        f"% KCBS CSV  : {kcbs_dir}",
        "% =============================================================================",
        "",
    ]
    for title, mapping in sections:
        lines.append(f"% --- {title} ---")
        for name, val in mapping.items():
            lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
        lines.append("")
    return "\n".join(lines)


def export_macros(sorkin_dir: Path, kcbs_dir: Path, out_tex: Path) -> tuple[dict[str, str], list[str]]:
    warnings: list[str] = []
    sections: list[tuple[str, dict[str, str]]] = [
        ("Sweep 1: Readout Saturation & Binary Probability Trap", _parse_sweep_1(sorkin_dir)),
        ("Sweep 2: Recurrent Loop Leakage Calibration", _parse_sweep_2(sorkin_dir)),
        ("Sweep 3: Dephasing & SNR Floor", _parse_sweep_3(sorkin_dir)),
        ("Sweep 4: Finite-Trial ROC & Sample-Size Power (LHS Phases)", _parse_sweep_4(sorkin_dir, warnings)),
        ("Sweep 5: 5-Mode Visibility Cliff & Dark-Count Sensitivity", _parse_sweep_5(kcbs_dir)),
        ("Sweep 6: Adaptation Rejection (B1) & Basis-Drift Tolerance (C)", _parse_sweep_6(kcbs_dir)),
        ("Sweep 7: Finite-Trial Power & Joint Lever 1 + Lever 2 Matrix", _parse_sweep_7(kcbs_dir)),
    ]

    tex_content = render_latex_macros(sections, sorkin_dir=sorkin_dir, kcbs_dir=kcbs_dir)
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(tex_content, encoding="utf-8")

    flat: dict[str, str] = {}
    for _, mapping in sections:
        flat.update(mapping)
    return flat, warnings
