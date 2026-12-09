from __future__ import annotations
import numpy as np


def benjamini_hochberg_fdr(p_values: np.ndarray | list[float], q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg FDR control across K multi-unit / multi-ensemble tests.

    Returns
    -------
    q_values : np.ndarray
        BH-adjusted q-values (clipped to [0, 1]).
    rejected : np.ndarray of bool
        True where q_value <= q.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float), np.array([], dtype=bool)
    order = np.argsort(p)
    ranks = np.arange(1, m + 1, dtype=float)
    p_sorted = p[order]
    q_sorted = np.minimum.accumulate((p_sorted * m / ranks)[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q_vals = np.empty(m, dtype=float)
    q_vals[order] = q_sorted
    return q_vals, (q_vals <= q)
