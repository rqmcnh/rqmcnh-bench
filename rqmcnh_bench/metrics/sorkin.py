from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SorkinResult:
    I_AB: float
    I_BC: float
    I_CA: float
    I_ABC: float
    delta_pair: float
    kappa: float
    kappa_single: float
    se_I_ABC: float
    z_I_ABC: float
    max_z_pair: float
    kappa_ci95: tuple[float, float]


def _sorkin_from_means(y: dict[str, float]) -> tuple[float, float, float, float, float, float, float]:
    I_AB = y["AB"] - y["A"] - y["B"] + y["0"]
    I_BC = y["BC"] - y["B"] - y["C"] + y["0"]
    I_CA = y["CA"] - y["C"] - y["A"] + y["0"]
    I_ABC = y["ABC"] - y["AB"] - y["BC"] - y["CA"] + y["A"] + y["B"] + y["C"] - y["0"]

    delta_pair = abs(I_AB) + abs(I_BC) + abs(I_CA)
    kappa = I_ABC / delta_pair if delta_pair > 1e-12 else np.nan

    denom_single = (y["A"] + y["B"] + y["C"]) - 3.0 * y["0"]
    kappa_single = I_ABC / denom_single if abs(denom_single) > 1e-12 else np.nan
    return I_AB, I_BC, I_CA, I_ABC, delta_pair, kappa, kappa_single


def _block_bootstrap_means(
    arr: np.ndarray,
    n_boot: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Moving-block bootstrap of sample means preserving temporal autocorrelation."""
    v = np.asarray(arr, dtype=float)
    n = len(v)
    if block_size <= 1 or block_size >= n:
        return rng.choice(v, size=(n_boot, n), replace=True).mean(axis=1)

    n_blocks = int(np.ceil(n / block_size))
    # Contiguous non-overlapping or overlapping moving blocks of length block_size
    max_start = n - block_size + 1
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(block_size)
    idx = (starts[..., None] + offsets).reshape(n_boot, n_blocks * block_size)[:, :n]
    return v[idx].mean(axis=1)


def estimate_sorkin(
    counts: dict[str, np.ndarray],
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
    block_size: int = 1,
) -> SorkinResult:
    if rng is None:
        rng = np.random.default_rng(42)

    means = {k: float(np.mean(v)) for k, v in counts.items()}
    var_means = {k: float(np.var(v, ddof=1) / len(v)) for k, v in counts.items()}

    I_AB, I_BC, I_CA, I_ABC, delta_pair, kappa, kappa_single = _sorkin_from_means(means)
    se_I_ABC = float(np.sqrt(sum(var_means.values())))
    z_I_ABC = I_ABC / se_I_ABC if se_I_ABC > 0 else np.nan

    se_ab = float(np.sqrt(var_means["AB"] + var_means["A"] + var_means["B"] + var_means["0"]))
    se_bc = float(np.sqrt(var_means["BC"] + var_means["B"] + var_means["C"] + var_means["0"]))
    se_ca = float(np.sqrt(var_means["CA"] + var_means["C"] + var_means["A"] + var_means["0"]))
    max_z_pair = float(
        max(
            abs(I_AB) / se_ab if se_ab > 0 else 0.0,
            abs(I_BC) / se_bc if se_bc > 0 else 0.0,
            abs(I_CA) / se_ca if se_ca > 0 else 0.0,
        )
    )

    boot_kappas = np.empty(n_boot, dtype=float)
    boot_means = {
        k: _block_bootstrap_means(v, n_boot=n_boot, block_size=block_size, rng=rng)
        for k, v in counts.items()
    }
    for b in range(n_boot):
        yb = {k: float(boot_means[k][b]) for k in counts}
        boot_kappas[b] = _sorkin_from_means(yb)[5]

    valid = boot_kappas[np.isfinite(boot_kappas)]
    ci = (float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))) if len(valid) else (np.nan, np.nan)

    return SorkinResult(
        I_AB=I_AB,
        I_BC=I_BC,
        I_CA=I_CA,
        I_ABC=I_ABC,
        delta_pair=delta_pair,
        kappa=kappa,
        kappa_single=kappa_single,
        se_I_ABC=se_I_ABC,
        z_I_ABC=z_I_ABC,
        max_z_pair=max_z_pair,
        kappa_ci95=ci,
    )
