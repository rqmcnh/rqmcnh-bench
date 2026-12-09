from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


def dft_unitary(dim: int) -> np.ndarray:
    j, k = np.meshgrid(np.arange(dim), np.arange(dim), indexing="ij")
    return np.exp(2j * np.pi * j * k / dim) / np.sqrt(dim)


class KCBSCircuitModel(ABC):
    @abstractmethod
    def simulate_context(
        self, context_idx: int, n_trials: int, rng: np.random.Generator
    ) -> np.ndarray:
        ...

    def run_kcbs_battery(
        self, n_trials: int, rng: np.random.Generator
    ) -> dict[int, np.ndarray]:
        return {k: self.simulate_context(k, n_trials, rng) for k in range(5)}


class NonContextualJointModel(KCBSCircuitModel):
    def __init__(self, noise_flip: float = 0.0) -> None:
        self.noise_flip = noise_flip
        self._support = np.array(
            [
                [+1, -1, +1, -1, -1],
                [-1, +1, -1, +1, -1],
                [-1, -1, +1, -1, +1],
                [+1, -1, -1, +1, -1],
                [-1, +1, -1, -1, +1],
            ],
            dtype=int,
        )

    def simulate_context(
        self, context_idx: int, n_trials: int, rng: np.random.Generator
    ) -> np.ndarray:
        idx = rng.integers(0, len(self._support), size=n_trials)
        full_state = self._support[idx]
        pair = full_state[:, [context_idx, (context_idx + 1) % 5]].copy()
        if self.noise_flip > 0.0:
            flips = rng.random(pair.shape) < self.noise_flip
            pair[flips] *= -1
        return pair


class AdaptiveDisturbedBiophysicalModel(KCBSCircuitModel):
    def __init__(
        self,
        V_drive_1: float = 0.62,
        V_drive_2: float = 0.20,
        w_inhib_spike: float = 3.15,
        w_adapt_tonic: float = 0.0,
        noise_std: float = 1.0,
    ) -> None:
        self.V_drive_1 = V_drive_1
        self.V_drive_2 = V_drive_2
        self.w_inhib_spike = w_inhib_spike
        self.w_adapt_tonic = w_adapt_tonic
        self.noise_std = noise_std

    def simulate_context(
        self, context_idx: int, n_trials: int, rng: np.random.Generator
    ) -> np.ndarray:
        v1 = self.V_drive_1 + self.noise_std * rng.standard_normal(n_trials)
        s1 = (v1 > 0.0).astype(int)
        v2 = (
            self.V_drive_2
            - self.w_adapt_tonic
            - self.w_inhib_spike * s1
            + self.noise_std * rng.standard_normal(n_trials)
        )
        s2 = (v2 > 0.0).astype(int)
        return np.column_stack([2 * s1 - 1, 2 * s2 - 1])


class BalancedWTASignalingModel(KCBSCircuitModel):
    def __init__(self, anti_corr_prob: float = 0.92) -> None:
        self.anti_corr_prob = anti_corr_prob

    def simulate_context(
        self, context_idx: int, n_trials: int, rng: np.random.Generator
    ) -> np.ndarray:
        r1 = rng.choice(np.array([-1, 1], dtype=int), size=n_trials)
        flip = rng.random(n_trials) < self.anti_corr_prob
        r2 = np.where(flip, -r1, r1)
        return np.column_stack([r1, r2])


class KCBSFiveModeQMCModel(KCBSCircuitModel):
    def __init__(
        self,
        T_ms: float = 15.0,
        gamma_dephase_per_ms: float = 0.005,
        dephase_mode: str = "physical_5mode",
        basis_drift_rad: float = 0.0,
        p_dark: float = 0.0,
    ) -> None:
        self.T_ms = T_ms
        self.gamma_dephase_per_ms = gamma_dephase_per_ms
        self.dephase_mode = dephase_mode
        self.basis_drift_rad = basis_drift_rad
        self.p_dark = p_dark

        F5 = dft_unitary(5)
        self.V = F5[:, [1, 2, 3]]

        cos_t = 5.0 ** (-0.25)
        sin_t = np.sqrt(1.0 - 5.0 ** (-0.5))
        alphas = 4.0 * np.pi * np.arange(5) / 5.0
        self.v_3d = np.column_stack(
            [sin_t * np.cos(alphas), sin_t * np.sin(alphas), np.full(5, cos_t)]
        )

        self.psi_0 = self.V @ np.array([0.0, 0.0, 1.0], dtype=complex)
        self.w_5d = (self.V @ self.v_3d.T).T
        self.U_contexts = [self._build_context_unitary(k) for k in range(5)]

    def _build_context_unitary(self, k: int) -> np.ndarray:
        wa = self.w_5d[k]
        wb = self.w_5d[(k + 1) % 5]
        A = np.vstack([wa.conj(), wb.conj()])
        _, _, Vh = np.linalg.svd(A, full_matrices=True)
        U_ideal = np.vstack([wa.conj(), wb.conj(), Vh[2:]])

        if self.basis_drift_rad == 0.0:
            return U_ideal

        angle = self.basis_drift_rad * (1.0 + 0.25 * np.sin(2.0 * np.pi * k / 5.0))
        R_drift = np.eye(5, dtype=complex)
        c, s = np.cos(angle), np.sin(angle)
        R_drift[1, 1], R_drift[1, 2] = c, -s
        R_drift[2, 1], R_drift[2, 2] = s, c
        return R_drift @ U_ideal

    def context_born_probs(self, context_idx: int) -> tuple[float, float, float]:
        decay = float(np.exp(-self.gamma_dephase_per_ms * self.T_ms))
        rho_0 = np.outer(self.psi_0, np.conj(self.psi_0))

        if self.dephase_mode == "physical_5mode":
            mask = np.full((5, 5), decay, dtype=float)
            np.fill_diagonal(mask, 1.0)
            rho = rho_0 * mask
        elif self.dephase_mode == "subspace_3mode":
            P_3 = self.V @ self.V.conj().T
            rho = decay * rho_0 + (1.0 - decay) * (P_3 / 3.0)
        else:
            raise ValueError(f"Unknown dephase_mode: {self.dephase_mode}")

        U_k = self.U_contexts[context_idx]
        rho_out = U_k @ rho @ U_k.conj().T
        q1 = float(np.clip(np.real(rho_out[0, 0]), 0.0, 1.0))
        q2 = float(np.clip(np.real(rho_out[1, 1]), 0.0, 1.0))
        q_orth = max(0.0, 1.0 - q1 - q2)
        total = q1 + q2 + q_orth
        return q1 / total, q2 / total, q_orth / total

    def simulate_context(
        self, context_idx: int, n_trials: int, rng: np.random.Generator
    ) -> np.ndarray:
        q1, q2, q_orth = self.context_born_probs(context_idx)
        clicks = rng.choice(3, size=n_trials, p=[q1, q2, q_orth])
        e1 = (clicks == 0).astype(int)
        e2 = (clicks == 1).astype(int)

        if self.p_dark > 0.0:
            d1 = (rng.random(n_trials) < self.p_dark).astype(int)
            d2 = (rng.random(n_trials) < self.p_dark).astype(int)
            e1 = np.maximum(e1, d1)
            e2 = np.maximum(e2, d2)

        return np.column_stack([2 * e1 - 1, 2 * e2 - 1])
