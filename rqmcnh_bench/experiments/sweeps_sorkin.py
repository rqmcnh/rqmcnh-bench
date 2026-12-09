from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np

from rqmcnh_bench.models.base import SORKIN_MASKS, StimulusConfig
from rqmcnh_bench.models.model_b_biophysical import BiophysicalNonlinearModel
from rqmcnh_bench.models.model_c_qmc import NoisySingleModeQMCModel
from rqmcnh_bench.metrics.sorkin import _sorkin_from_means, estimate_sorkin

_trapz = getattr(np, "trapezoid", np.trapz)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _exact_sorkin_model_c(
    model: NoisySingleModeQMCModel,
    stim: StimulusConfig,
    observable: str = "mean_count",
) -> tuple[float, float, float]:
    exact_means: dict[str, float] = {}
    for key, mask in SORKIN_MASKS.items():
        q_s = model.born_intensity(mask, stim)
        lam = model.baseline_spikes + model.gain_spikes * (q_s / (1.0 + model.eps_sat * q_s))
        if observable == "mean_count":
            exact_means[key] = lam
        elif observable == "binary_spike":
            exact_means[key] = float(1.0 - np.exp(-lam))
        else:
            raise ValueError(f"Unknown observable: {observable}")

    _, _, _, I_ABC, delta_pair, kappa, _ = _sorkin_from_means(exact_means)
    return float(delta_pair), float(I_ABC), float(kappa)


def _fast_sorkin_stats(counts: dict[str, np.ndarray]) -> dict[str, float]:
    means = {k: float(np.mean(v)) for k, v in counts.items()}
    var_m = {k: float(np.var(v, ddof=1) / len(v)) for k, v in counts.items()}

    I_AB, I_BC, I_CA, I_ABC, delta_pair, kappa, kappa_single = _sorkin_from_means(means)
    se_abc = float(np.sqrt(sum(var_m.values())))
    z_abc = I_ABC / se_abc if se_abc > 0.0 else 0.0

    se_ab = float(np.sqrt(var_m["AB"] + var_m["A"] + var_m["B"] + var_m["0"]))
    se_bc = float(np.sqrt(var_m["BC"] + var_m["B"] + var_m["C"] + var_m["0"]))
    se_ca = float(np.sqrt(var_m["CA"] + var_m["C"] + var_m["A"] + var_m["0"]))

    z_pairs = [
        abs(I_AB) / se_ab if se_ab > 0.0 else 0.0,
        abs(I_BC) / se_bc if se_bc > 0.0 else 0.0,
        abs(I_CA) / se_ca if se_ca > 0.0 else 0.0,
    ]
    return {
        "I_ABC": float(I_ABC),
        "delta_pair": float(delta_pair),
        "kappa": float(kappa),
        "kappa_single": float(kappa_single),
        "se_I_ABC": se_abc,
        "z_I_ABC": float(z_abc),
        "max_z_pair": float(max(z_pairs)),
    }


def _latin_hypercube_phases(n_samples: int, rng: np.random.Generator) -> list[tuple[float, float, float]]:
    u1 = (np.arange(n_samples) + rng.random(n_samples)) / n_samples
    u2 = (np.arange(n_samples) + rng.random(n_samples)) / n_samples
    rng.shuffle(u1)
    rng.shuffle(u2)
    return [(0.0, float(2.0 * np.pi * a), float(2.0 * np.pi * b)) for a, b in zip(u1, u2)]


def _compute_roc(
    scores_pos: np.ndarray,
    scores_neg: np.ndarray,
    target_fpr: float = 0.05,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    thresholds = np.concatenate(([np.inf], np.sort(np.unique(np.concatenate([scores_pos, scores_neg])))[::-1], [-np.inf]))
    tpr = np.array([float(np.mean(scores_pos >= t)) for t in thresholds], dtype=float)
    fpr = np.array([float(np.mean(scores_neg >= t)) for t in thresholds], dtype=float)

    auc = float(_trapz(tpr, fpr))
    tpr_at_target = float(np.interp(target_fpr, fpr, tpr))
    return auc, tpr_at_target, fpr, tpr


def run_sweep_1_readout_saturation(
    rng: np.random.Generator,
    n_trials: int = 6_000,
    n_boot: int = 800,
    fast: bool = False,
) -> tuple[list[dict], list[dict]]:
    stim = StimulusConfig()
    eps_grid = np.linspace(0.0, 0.5, 7 if fast else 16)

    rows_1a: list[dict] = []
    for eps in eps_grid:
        model = NoisySingleModeQMCModel(
            gain_spikes=2.5,
            baseline_spikes=0.45,
            gamma_dephase_per_ms=0.02,
            eta_loop=0.0,
            eps_sat=float(eps),
        )
        raw_counts = model.run_sorkin_battery(stim, n_trials=n_trials, rng=rng)
        binary_counts = {k: (v >= 1).astype(float) for k, v in raw_counts.items()}

        for obs_name, obs_data in (("mean_count", raw_counts), ("binary_spike", binary_counts)):
            ex_delta, ex_iabc, ex_kappa = _exact_sorkin_model_c(model, stim, observable=obs_name)
            res = estimate_sorkin(obs_data, n_boot=n_boot, rng=rng)
            rows_1a.append(
                {
                    "observable": obs_name,
                    "eps_sat": round(float(eps), 5),
                    "exact_delta_pair": round(ex_delta, 6),
                    "exact_kappa": round(ex_kappa, 6),
                    "exact_abs_kappa": round(abs(ex_kappa), 6),
                    "emp_kappa": round(float(res.kappa), 6),
                    "ci95_low": round(float(res.kappa_ci95[0]), 6),
                    "ci95_high": round(float(res.kappa_ci95[1]), 6),
                    "z_I_ABC": round(float(res.z_I_ABC), 4),
                }
            )

    gain_grid = np.linspace(0.15, 4.0, 8 if fast else 18)
    rows_1b: list[dict] = []
    for gain in gain_grid:
        model = NoisySingleModeQMCModel(
            gain_spikes=float(gain),
            baseline_spikes=0.10,
            gamma_dephase_per_ms=0.02,
            eta_loop=0.0,
            eps_sat=0.0,
        )
        raw_counts = model.run_sorkin_battery(stim, n_trials=n_trials, rng=rng)
        binary_counts = {k: (v >= 1).astype(float) for k, v in raw_counts.items()}

        for obs_name, obs_data in (("mean_count", raw_counts), ("binary_spike", binary_counts)):
            _, _, ex_kappa = _exact_sorkin_model_c(model, stim, observable=obs_name)
            res = estimate_sorkin(obs_data, n_boot=n_boot, rng=rng)
            rows_1b.append(
                {
                    "observable": obs_name,
                    "gain_spikes": round(float(gain), 4),
                    "exact_kappa": round(ex_kappa, 6),
                    "exact_abs_kappa": round(abs(ex_kappa), 6),
                    "emp_kappa": round(float(res.kappa), 6),
                    "ci95_low": round(float(res.kappa_ci95[0]), 6),
                    "ci95_high": round(float(res.kappa_ci95[1]), 6),
                }
            )

    return rows_1a, rows_1b


def run_sweep_2_recurrent_loops(
    rng: np.random.Generator,
    n_trials: int = 6_000,
    n_boot: int = 800,
    fast: bool = False,
) -> tuple[list[dict], tuple[float, float]]:
    stim = StimulusConfig()
    eta_grid = np.linspace(0.0, 0.15, 7 if fast else 16)

    exact_kappas = []
    raw_rows: list[dict] = []
    for eta in eta_grid:
        model = NoisySingleModeQMCModel(
            gain_spikes=2.5,
            baseline_spikes=0.45,
            gamma_dephase_per_ms=0.02,
            eta_loop=float(eta),
            eps_sat=0.0,
        )
        ex_delta, ex_iabc, ex_kappa = _exact_sorkin_model_c(model, stim, observable="mean_count")
        exact_kappas.append(ex_kappa)

        counts = model.run_sorkin_battery(stim, n_trials=n_trials, rng=rng)
        res = estimate_sorkin(counts, n_boot=n_boot, rng=rng)
        raw_rows.append(
            {
                "eta_loop": round(float(eta), 5),
                "exact_delta_pair": round(ex_delta, 6),
                "exact_I_ABC": round(ex_iabc, 6),
                "exact_kappa": round(ex_kappa, 6),
                "emp_kappa": round(float(res.kappa), 6),
                "ci95_low": round(float(res.kappa_ci95[0]), 6),
                "ci95_high": round(float(res.kappa_ci95[1]), 6),
                "z_I_ABC": round(float(res.z_I_ABC), 4),
            }
        )

    X = np.column_stack([eta_grid, eta_grid ** 2])
    y = np.asarray(exact_kappas, dtype=float)
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    c1, c2 = float(coeffs[0]), float(coeffs[1])

    for eta, row in zip(eta_grid, raw_rows):
        row["fit_kappa"] = round(float(c1 * eta + c2 * (eta ** 2)), 6)
        row["fit_c1"] = round(c1, 6)
        row["fit_c2"] = round(c2, 6)

    return raw_rows, (c1, c2)


def run_sweep_3_dephasing_snr(
    rng: np.random.Generator,
    n_trials: int = 5_000,
    n_reps: int = 80,
    fast: bool = False,
) -> list[dict]:
    stim = StimulusConfig()
    gamma_grid = np.linspace(0.0, 0.35, 8 if fast else 18)
    reps = 25 if fast else n_reps
    z_pair_crit = 2.81
    z_abc_crit = 3.00

    rows: list[dict] = []
    for gamma in gamma_grid:
        model = NoisySingleModeQMCModel(
            gain_spikes=2.5,
            baseline_spikes=0.45,
            gamma_dephase_per_ms=float(gamma),
            eta_loop=0.0,
            eps_sat=0.0,
        )
        ex_delta, _, _ = _exact_sorkin_model_c(model, stim, observable="mean_count")

        deltas = np.empty(reps, dtype=float)
        z_abcs = np.empty(reps, dtype=float)
        detected_pair = 0
        false_reject_sorkin = 0

        for r in range(reps):
            counts = model.run_sorkin_battery(stim, n_trials=n_trials, rng=rng)
            st = _fast_sorkin_stats(counts)
            deltas[r] = st["delta_pair"]
            z_abcs[r] = st["z_I_ABC"]
            if st["max_z_pair"] > z_pair_crit:
                detected_pair += 1
            if abs(st["z_I_ABC"]) > z_abc_crit:
                false_reject_sorkin += 1

        rows.append(
            {
                "gamma_per_ms": round(float(gamma), 5),
                "coherence_exp": round(float(np.exp(-gamma * stim.T_ms)), 6),
                "n_trials": n_trials,
                "n_reps": reps,
                "exact_delta_pair": round(ex_delta, 6),
                "mean_delta_pair": round(float(np.mean(deltas)), 6),
                "p05_delta_pair": round(float(np.percentile(deltas, 5)), 6),
                "p95_delta_pair": round(float(np.percentile(deltas, 95)), 6),
                "pair_detection_rate": round(detected_pair / reps, 4),
                "pair_fnr": round(1.0 - detected_pair / reps, 4),
                "mean_z_I_ABC": round(float(np.mean(z_abcs)), 4),
                "std_z_I_ABC": round(float(np.std(z_abcs, ddof=1)), 4),
                "sorkin_false_reject_rate": round(false_reject_sorkin / reps, 4),
            }
        )
    return rows


def run_sweep_4_roc_power(
    rng: np.random.Generator,
    n_reps: int = 40,
    fast: bool = False,
) -> tuple[list[dict], list[dict]]:
    n_grid = [100, 300, 1_000, 3_000, 8_000] if fast else [100, 300, 1_000, 3_000, 10_000, 30_000]
    reps = 16 if fast else n_reps
    z_crit = 3.0

    model_b = BiophysicalNonlinearModel(g_bar=(0.08, 0.08, 0.08), c_shunt=0.45)
    model_c = NoisySingleModeQMCModel(
        gain_spikes=2.5,
        baseline_spikes=0.45,
        gamma_dephase_per_ms=0.02,
        eta_loop=0.0,
        eps_sat=0.0,
    )

    rows_summary: list[dict] = []
    rows_roc: list[dict] = []

    for n_trials in n_grid:
        lhs_phases = _latin_hypercube_phases(reps, rng)
        scores_b = np.empty(reps, dtype=float)
        scores_c = np.empty(reps, dtype=float)
        abs_kappa_b = np.empty(reps, dtype=float)
        abs_kappa_c = np.empty(reps, dtype=float)

        for idx, phases in enumerate(lhs_phases):
            stim = StimulusConfig(phases=phases)
            st_b = _fast_sorkin_stats(model_b.run_sorkin_battery(stim, n_trials=n_trials, rng=rng))
            st_c = _fast_sorkin_stats(model_c.run_sorkin_battery(stim, n_trials=n_trials, rng=rng))

            scores_b[idx] = abs(st_b["z_I_ABC"])
            scores_c[idx] = abs(st_c["z_I_ABC"])
            abs_kappa_b[idx] = abs(st_b["kappa"]) if np.isfinite(st_b["kappa"]) else np.nan
            abs_kappa_c[idx] = abs(st_c["kappa"]) if np.isfinite(st_c["kappa"]) else np.nan

        auc, tpr_at_5fpr, fpr_curve, tpr_curve = _compute_roc(scores_b, scores_c, target_fpr=0.05)
        tpr_3sig = float(np.mean(scores_b > z_crit))
        fpr_3sig = float(np.mean(scores_c > z_crit))

        rows_summary.append(
            {
                "n_trials_per_condition": n_trials,
                "total_trials_8cond": 8 * n_trials,
                "n_lhs_reps": reps,
                "roc_auc": round(auc, 5),
                "tpr_at_05fpr": round(tpr_at_5fpr, 4),
                "tpr_fixed_3sigma": round(tpr_3sig, 4),
                "fpr_fixed_3sigma": round(fpr_3sig, 4),
                "median_abs_z_B": round(float(np.median(scores_b)), 4),
                "median_abs_z_C": round(float(np.median(scores_c)), 4),
                "median_abs_kappa_B": round(float(np.nanmedian(abs_kappa_b)), 5),
                "median_abs_kappa_C": round(float(np.nanmedian(abs_kappa_c)), 5),
            }
        )

        fpr_out = np.linspace(0.0, 1.0, 51)
        tpr_out = np.interp(fpr_out, fpr_curve, tpr_curve)
        for fp, tp in zip(fpr_out, tpr_out):
            rows_roc.append(
                {
                    "n_trials_per_condition": n_trials,
                    "roc_auc": round(auc, 5),
                    "fpr": round(float(fp), 5),
                    "tpr": round(float(tp), 5),
                }
            )

    return rows_summary, rows_roc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("results_sorkin"))
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    n_trials_s12 = 3_000 if args.fast else 6_000
    n_boot_s12 = 400 if args.fast else 800
    n_trials_s3 = 2_500 if args.fast else 5_000

    s1a, s1b = run_sweep_1_readout_saturation(rng, n_trials=n_trials_s12, n_boot=n_boot_s12, fast=args.fast)
    _write_csv(args.out_dir / "sweep1a_saturation_eps.csv", s1a)
    _write_csv(args.out_dir / "sweep1b_gain_binary_trap.csv", s1b)

    s2_rows, (c1, c2) = run_sweep_2_recurrent_loops(rng, n_trials=n_trials_s12, n_boot=n_boot_s12, fast=args.fast)
    _write_csv(args.out_dir / "sweep2_recurrent_loops.csv", s2_rows)

    s3_rows = run_sweep_3_dephasing_snr(rng, n_trials=n_trials_s3, fast=args.fast)
    _write_csv(args.out_dir / "sweep3_dephasing_snr.csv", s3_rows)

    s4_summary, s4_roc = run_sweep_4_roc_power(rng, fast=args.fast)
    _write_csv(args.out_dir / "sweep4a_roc_power_summary.csv", s4_summary)
    _write_csv(args.out_dir / "sweep4b_roc_curves.csv", s4_roc)


if __name__ == "__main__":
    main()
