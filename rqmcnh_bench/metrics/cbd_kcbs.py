from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import numpy as np

TSIRELSON_KCBS = 4.0 * np.sqrt(5.0) - 5.0

ODD_PARITY_SIGNS = np.array(
    [s for s in product((-1, 1), repeat=5) if np.prod(s) == -1],
    dtype=float,
)


@dataclass(frozen=True)
class CbDKCBSResult:
    correlators: np.ndarray
    mu_first: np.ndarray
    mu_second: np.ndarray
    S_odd: float
    Delta_0: float
    Delta_C: float
    excess_over_tsirelson: float
    S_odd_ci95: tuple[float, float]
    Delta_0_ci95: tuple[float, float]
    Delta_C_ci95: tuple[float, float]
    p_delta_c: float
    verdict: str


def _pairs_to_cell_codes(pairs: np.ndarray) -> np.ndarray:
    """Encode (N, 2) binary outcomes in {-1,+1} as cell index 0:(1,1), 1:(1,-1), 2:(-1,1), 3:(-1,-1)."""
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError(f"Expected shape (N, 2), got {pairs.shape}")
    r1, r2 = pairs[:, 0], pairs[:, 1]
    return ((r1 < 0).astype(int) * 2 + (r2 < 0).astype(int))


def _counts_to_probs(pairs: np.ndarray) -> tuple[np.ndarray, int]:
    codes = _pairs_to_cell_codes(pairs)
    n = len(codes)
    counts = np.bincount(codes, minlength=4).astype(float)
    return counts / n, n


def _cbd_metrics_from_probs(probs: np.ndarray):
    p11, p10, p01, p00 = probs[..., 0], probs[..., 1], probs[..., 2], probs[..., 3]
    mu_first = (p11 + p10) - (p01 + p00)
    mu_second = (p11 + p01) - (p10 + p00)
    correlators = (p11 + p00) - (p10 + p01)

    mu_prev_second = np.roll(mu_second, shift=1, axis=-1)
    Delta_0 = np.sum(np.abs(mu_first - mu_prev_second), axis=-1)

    S_odd = np.max(correlators @ ODD_PARITY_SIGNS.T, axis=-1)
    Delta_C = S_odd - 3.0 - Delta_0
    return correlators, mu_first, mu_second, S_odd, Delta_0, Delta_C


def estimate_cbd_kcbs(
    context_outcomes: dict[int, np.ndarray],
    n_boot: int = 5000,
    rng: np.random.Generator | None = None,
    block_size: int = 1,
) -> CbDKCBSResult:
    if rng is None:
        rng = np.random.default_rng(42)

    probs = np.empty((5, 4), dtype=float)
    sample_sizes = np.empty(5, dtype=int)
    for k in range(5):
        probs[k], sample_sizes[k] = _counts_to_probs(context_outcomes[k])

    correlators, mu_first, mu_second, S_odd, Delta_0, Delta_C = _cbd_metrics_from_probs(probs)

    boot_probs = np.empty((n_boot, 5, 4), dtype=float)
    if block_size <= 1:
        for k in range(5):
            draws = rng.multinomial(sample_sizes[k], probs[k], size=n_boot)
            boot_probs[:, k, :] = draws / sample_sizes[k]
    else:
        for k in range(5):
            codes = _pairs_to_cell_codes(context_outcomes[k])
            n = len(codes)
            bs = min(block_size, n)
            n_blocks = int(np.ceil(n / bs))
            max_start = max(1, n - bs + 1)
            starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
            offsets = np.arange(bs)
            idx = (starts[..., None] + offsets).reshape(n_boot, n_blocks * bs)[:, :n]
            sampled = codes[idx]
            for cell in range(4):
                boot_probs[:, k, cell] = np.mean(sampled == cell, axis=1)

    _, _, _, S_odd_b, Delta_0_b, Delta_C_b = _cbd_metrics_from_probs(boot_probs)
    excess_b = (S_odd_b - Delta_0_b) - TSIRELSON_KCBS

    S_ci = (float(np.percentile(S_odd_b, 2.5)), float(np.percentile(S_odd_b, 97.5)))
    D0_ci = (float(np.percentile(Delta_0_b, 2.5)), float(np.percentile(Delta_0_b, 97.5)))
    DC_ci = (float(np.percentile(Delta_C_b, 2.5)), float(np.percentile(Delta_C_b, 97.5)))
    ex_low = float(np.percentile(excess_b, 2.5))
    p_delta_c = float((1 + np.sum(Delta_C_b <= 0.0)) / (n_boot + 1))

    if DC_ci[0] <= 0.0:
        verdict = "H0_or_B1_NonContextual"
    elif ex_low > 0.0:
        verdict = "B2_SuperQuantum_Signaling"
    else:
        verdict = "H1_Consistent"

    return CbDKCBSResult(
        correlators=correlators,
        mu_first=mu_first,
        mu_second=mu_second,
        S_odd=float(S_odd),
        Delta_0=float(Delta_0),
        Delta_C=float(Delta_C),
        excess_over_tsirelson=float((S_odd - Delta_0) - TSIRELSON_KCBS),
        S_odd_ci95=S_ci,
        Delta_0_ci95=D0_ci,
        Delta_C_ci95=DC_ci,
        p_delta_c=p_delta_c,
        verdict=verdict,
    )
