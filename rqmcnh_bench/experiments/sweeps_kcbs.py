from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from rqmcnh_bench.models.base import StimulusConfig
from rqmcnh_bench.models.model_a_linear import CommutingLinearModel
from rqmcnh_bench.models.model_b_biophysical import BiophysicalNonlinearModel
from rqmcnh_bench.models.model_c_qmc import NoisySingleModeQMCModel
from rqmcnh_bench.models.unified_circuits import (
    UnifiedBiophysicalWTACircuit,
    UnifiedLinearFilterCircuit,
    UnifiedSingleModeQMCCircuit,
)
from rqmcnh_bench.models.kcbs_models import (
    AdaptiveDisturbedBiophysicalModel,
    BalancedWTASignalingModel,
    KCBSFiveModeQMCModel,
    KCBSCircuitModel,
    NonContextualJointModel,
)
from rqmcnh_bench.metrics.sorkin import SorkinResult, estimate_sorkin
from rqmcnh_bench.metrics.cbd_kcbs import (
    CbDKCBSResult,
    TSIRELSON_KCBS,
    _cbd_metrics_from_probs,
    estimate_cbd_kcbs,
)


@dataclass(frozen=True)
class JointVerdict:
    label: str
    lever1_pairwise_active: bool
    lever1_sorkin_pass: bool
    lever2_verdict: str
    sorkin_z: float
    sorkin_kappa: float
    cbd_delta_c: float


def classify_joint_model(
    sorkin_res: SorkinResult,
    kcbs_res: CbDKCBSResult,
    z_crit: float = 3.0,
    kappa_tol: float = 0.05,
    z_pair_crit: float = 2.81,
) -> JointVerdict:
    pairwise_active = bool(sorkin_res.max_z_pair > z_pair_crit)
    kappa_abs = abs(sorkin_res.kappa) if np.isfinite(sorkin_res.kappa) else np.inf
    z_abs = abs(sorkin_res.z_I_ABC) if np.isfinite(sorkin_res.z_I_ABC) else np.inf

    sorkin_violated = pairwise_active and (z_abs > z_crit) and (kappa_abs > kappa_tol)
    sorkin_pass = pairwise_active and (not sorkin_violated)

    if kcbs_res.verdict == "B2_SuperQuantum_Signaling":
        label = "H0p_SuperQuantum_Signaling"
    elif sorkin_violated:
        label = "H0p_Nonlinear_Biophysical"
    elif sorkin_pass and kcbs_res.verdict == "H1_Consistent":
        label = "H1_SingleMode_QMC"
    elif (not pairwise_active) and kcbs_res.verdict == "H0_or_B1_NonContextual":
        label = "H0_Commuting_Linear"
    else:
        label = "H1_SubThreshold_or_Ambiguous"

    return JointVerdict(
        label=label,
        lever1_pairwise_active=pairwise_active,
        lever1_sorkin_pass=sorkin_pass,
        lever2_verdict=kcbs_res.verdict,
        sorkin_z=float(sorkin_res.z_I_ABC),
        sorkin_kappa=float(sorkin_res.kappa),
        cbd_delta_c=float(kcbs_res.Delta_C),
    )


def exact_kcbs_delta_c(model: KCBSFiveModeQMCModel) -> tuple[float, float, float]:
    probs = np.empty((5, 4), dtype=float)
    p_d = model.p_dark
    for k in range(5):
        q1, q2, q_orth = model.context_born_probs(k)
        p11 = q1 * p_d + q2 * p_d + q_orth * (p_d ** 2)
        p10 = q1 * (1.0 - p_d) + q_orth * p_d * (1.0 - p_d)
        p01 = q2 * (1.0 - p_d) + q_orth * p_d * (1.0 - p_d)
        p00 = q_orth * ((1.0 - p_d) ** 2)
        probs[k] = [p11, p10, p01, p00]

    _, _, _, S_odd, Delta_0, Delta_C = _cbd_metrics_from_probs(probs)
    return float(S_odd), float(Delta_0), float(Delta_C)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_sweep_5_visibility_cliff(
    rng: np.random.Generator,
    n_trials: int = 10_000,
    n_boot: int = 1500,
    fast: bool = False,
) -> list[dict]:
    gammas = np.linspace(0.0, 0.045, 7 if fast else 19)
    p_darks = [0.0, 0.05, 0.10] if fast else [0.0, 0.02, 0.05, 0.10, 0.15]
    modes = ["physical_5mode", "subspace_3mode"]

    rows: list[dict] = []
    for mode in modes:
        for p_dark in p_darks:
            for gamma in gammas:
                model = KCBSFiveModeQMCModel(
                    T_ms=15.0,
                    gamma_dephase_per_ms=float(gamma),
                    dephase_mode=mode,
                    p_dark=float(p_dark),
                )
                S_exact, D0_exact, DC_exact = exact_kcbs_delta_c(model)
                outcomes = model.run_kcbs_battery(n_trials=n_trials, rng=rng)
                res = estimate_cbd_kcbs(outcomes, n_boot=n_boot, rng=rng)
                rows.append(
                    {
                        "dephase_mode": mode,
                        "gamma_per_ms": round(float(gamma), 6),
                        "visibility_exp": round(float(np.exp(-gamma * 15.0)), 6),
                        "p_dark": p_dark,
                        "exact_S_odd": round(S_exact, 5),
                        "exact_Delta_C": round(DC_exact, 5),
                        "emp_S_odd": round(res.S_odd, 5),
                        "emp_Delta_0": round(res.Delta_0, 5),
                        "emp_Delta_C": round(res.Delta_C, 5),
                        "ci95_low": round(res.Delta_C_ci95[0], 5),
                        "ci95_high": round(res.Delta_C_ci95[1], 5),
                        "verdict": res.verdict,
                    }
                )
    return rows


def run_sweep_6_adaptation_vs_drift(
    rng: np.random.Generator,
    n_trials: int = 8_000,
    n_boot: int = 1500,
    fast: bool = False,
) -> tuple[list[dict], list[dict]]:
    w_inhib_grid = np.linspace(0.5, 4.0, 6 if fast else 15)
    w_tonic_grid = [0.0, 0.5] if fast else [0.0, 0.25, 0.5, 1.0]
    rows_b1: list[dict] = []

    for w_tonic in w_tonic_grid:
        for w_inh in w_inhib_grid:
            model_b1 = AdaptiveDisturbedBiophysicalModel(
                w_inhib_spike=float(w_inh),
                w_adapt_tonic=float(w_tonic),
            )
            outcomes = model_b1.run_kcbs_battery(n_trials=n_trials, rng=rng)
            res = estimate_cbd_kcbs(outcomes, n_boot=n_boot, rng=rng)
            naive_fp = bool(res.S_odd_ci95[0] > 3.0)
            cbd_fp = bool(res.Delta_C_ci95[0] > 0.0)
            rows_b1.append(
                {
                    "w_inhib_spike": round(float(w_inh), 4),
                    "w_adapt_tonic": round(float(w_tonic), 4),
                    "S_odd": round(res.S_odd, 5),
                    "naive_excess": round(res.S_odd - 3.0, 5),
                    "Delta_0": round(res.Delta_0, 5),
                    "Delta_C": round(res.Delta_C, 5),
                    "naive_false_positive": naive_fp,
                    "cbd_false_positive": cbd_fp,
                    "verdict": res.verdict,
                }
            )

    drift_grid = np.linspace(0.0, 0.35, 6 if fast else 15)
    rows_c_drift: list[dict] = []

    for drift in drift_grid:
        model_c = KCBSFiveModeQMCModel(
            T_ms=15.0,
            gamma_dephase_per_ms=0.004,
            dephase_mode="physical_5mode",
            basis_drift_rad=float(drift),
        )
        outcomes = model_c.run_kcbs_battery(n_trials=n_trials, rng=rng)
        res = estimate_cbd_kcbs(outcomes, n_boot=n_boot, rng=rng)
        rows_c_drift.append(
            {
                "basis_drift_rad": round(float(drift), 4),
                "S_odd": round(res.S_odd, 5),
                "Delta_0": round(res.Delta_0, 5),
                "Delta_C": round(res.Delta_C, 5),
                "ci95_low": round(res.Delta_C_ci95[0], 5),
                "retained_h1": res.verdict == "H1_Consistent",
                "verdict": res.verdict,
            }
        )

    return rows_b1, rows_c_drift


def run_sweep_7_power_and_joint_matrix(
    rng: np.random.Generator,
    n_reps: int = 30,
    n_boot: int = 1000,
    fast: bool = False,
) -> tuple[list[dict], list[dict]]:
    n_grid = [500, 2000, 5000] if fast else [200, 500, 1000, 2500, 5000, 10000]
    reps_power = 8 if fast else n_reps

    lever2_models: dict[str, KCBSCircuitModel] = {
        "Model_A_Linear": NonContextualJointModel(),
        "Model_B1_Adaptive": AdaptiveDisturbedBiophysicalModel(),
        "Model_B2_WTA_SuperQ": BalancedWTASignalingModel(anti_corr_prob=0.92),
        "Model_C_QMC_LowNoise": KCBSFiveModeQMCModel(gamma_dephase_per_ms=0.005),
    }

    rows_power: list[dict] = []
    for name, model in lever2_models.items():
        for n_trials in n_grid:
            verdict_counts = {
                "H0_or_B1_NonContextual": 0,
                "H1_Consistent": 0,
                "B2_SuperQuantum_Signaling": 0,
            }
            delta_cs = []
            for _ in range(reps_power):
                outcomes = model.run_kcbs_battery(n_trials=n_trials, rng=rng)
                res = estimate_cbd_kcbs(outcomes, n_boot=n_boot, rng=rng)
                verdict_counts[res.verdict] += 1
                delta_cs.append(res.Delta_C)
            rows_power.append(
                {
                    "model": name,
                    "n_trials_per_context": n_trials,
                    "n_reps": reps_power,
                    "mean_Delta_C": round(float(np.mean(delta_cs)), 5),
                    "rate_NonContextual": round(verdict_counts["H0_or_B1_NonContextual"] / reps_power, 4),
                    "rate_H1_Consistent": round(verdict_counts["H1_Consistent"] / reps_power, 4),
                    "rate_SuperQuantum": round(verdict_counts["B2_SuperQuantum_Signaling"] / reps_power, 4),
                }
            )

    stim = StimulusConfig()
    n_sorkin = 2500 if fast else 6000
    n_kcbs = 3000 if fast else 6000
    reps_joint = 6 if fast else 20

    joint_benchmarks = [
        ("True_H0_Linear", UnifiedLinearFilterCircuit()),
        (
            "True_H0p_Adaptive_B1",
            UnifiedBiophysicalWTACircuit(
                g_wta_sym=0.0, g_inhib_asym=3.0, g_drive_kcbs=0.055, drive_asym=0.025
            ),
        ),
        (
            "True_H0p_WTA_SuperQ_B2",
            UnifiedBiophysicalWTACircuit(
                g_wta_sym=1.20, g_inhib_asym=0.0, g_drive_kcbs=0.050, drive_asym=0.0
            ),
        ),
        (
            "True_H0p_WTA_SubTsirelson_B2",
            UnifiedBiophysicalWTACircuit(
                g_wta_sym=0.32, g_inhib_asym=0.0, g_drive_kcbs=0.044, drive_asym=0.0
            ),
        ),
        (
            "True_H1_SingleMode_QMC",
            UnifiedSingleModeQMCCircuit(
                gain_spikes=2.5, G_pop_kcbs=6.0, gamma_dephase_per_ms=0.005
            ),
        ),
    ]

    rows_joint: list[dict] = []
    for true_name, circuit in joint_benchmarks:
        tally: dict[str, int] = {}
        l2_only_h1 = 0
        for _ in range(reps_joint):
            s_counts = circuit.run_sorkin_battery(stim=stim, n_trials=n_sorkin, rng=rng)
            s_res = estimate_sorkin(s_counts, n_boot=n_boot, rng=rng)

            k_outcomes = circuit.run_kcbs_battery(n_trials=n_kcbs, rng=rng)
            k_res = estimate_cbd_kcbs(k_outcomes, n_boot=n_boot, rng=rng)

            if k_res.verdict == "H1_Consistent":
                l2_only_h1 += 1

            jv = classify_joint_model(s_res, k_res)
            tally[jv.label] = tally.get(jv.label, 0) + 1

        rows_joint.append(
            {
                "true_hypothesis": true_name,
                "n_reps": reps_joint,
                "lever2_only_H1_rate": round(l2_only_h1 / reps_joint, 4),
                "pred_H0_Linear": round(tally.get("H0_Commuting_Linear", 0) / reps_joint, 4),
                "pred_H0p_Nonlinear": round(tally.get("H0p_Nonlinear_Biophysical", 0) / reps_joint, 4),
                "pred_H0p_SuperQ": round(tally.get("H0p_SuperQuantum_Signaling", 0) / reps_joint, 4),
                "pred_H1_QMC": round(tally.get("H1_SingleMode_QMC", 0) / reps_joint, 4),
                "pred_Ambiguous": round(tally.get("H1_SubThreshold_or_Ambiguous", 0) / reps_joint, 4),
            }
        )

    return rows_power, rows_joint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("results_kcbs"))
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    n_trials_s5 = 4_000 if args.fast else 10_000
    n_trials_s6 = 4_000 if args.fast else 8_000

    s5_rows = run_sweep_5_visibility_cliff(rng, n_trials=n_trials_s5, fast=args.fast)
    _write_csv(args.out_dir / "sweep5_visibility_cliff.csv", s5_rows)

    s6_b1, s6_c = run_sweep_6_adaptation_vs_drift(rng, n_trials=n_trials_s6, fast=args.fast)
    _write_csv(args.out_dir / "sweep6a_adaptation_rejection.csv", s6_b1)
    _write_csv(args.out_dir / "sweep6b_basis_drift.csv", s6_c)

    s7_power, s7_joint = run_sweep_7_power_and_joint_matrix(rng, fast=args.fast)
    _write_csv(args.out_dir / "sweep7a_power_curve.csv", s7_power)
    _write_csv(args.out_dir / "sweep7b_joint_confusion.csv", s7_joint)


if __name__ == "__main__":
    main()
