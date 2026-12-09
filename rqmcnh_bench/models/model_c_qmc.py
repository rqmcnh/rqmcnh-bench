from __future__ import annotations
import numpy as np
from .base import NeuralCircuitModel, StimulusConfig


def dft_unitary(dim: int = 3) -> np.ndarray:
    j, k = np.meshgrid(np.arange(dim), np.arange(dim), indexing="ij")
    return np.exp(2j * np.pi * j * k / dim) / np.sqrt(dim)


class NoisySingleModeQMCModel(NeuralCircuitModel):
    def __init__(
        self,
        gain_spikes: float = 2.0,
        baseline_spikes: float = 0.45,
        gamma_dephase_per_ms: float = 0.02,
        eta_loop: float = 0.0,
        eps_sat: float = 0.0,
        readout_mode: int = 0,
        U: np.ndarray | None = None,
        R_feedback: np.ndarray | None = None,
        t_ref_ms: float = 0.0,
        p_burst: float = 0.0,
    ) -> None:
        self.gain_spikes = gain_spikes
        self.baseline_spikes = baseline_spikes
        self.gamma_dephase_per_ms = gamma_dephase_per_ms
        self.eta_loop = eta_loop
        self.eps_sat = eps_sat
        self.readout_mode = readout_mode
        self.U = dft_unitary(3) if U is None else U
        self.t_ref_ms = t_ref_ms
        self.p_burst = p_burst

        if R_feedback is None:
            R = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=complex) / 2.0
            self.R_feedback = R
        else:
            self.R_feedback = R_feedback

    def born_intensity(self, mask: tuple[int, int, int], stim: StimulusConfig) -> float:
        amps = np.asarray(stim.amps, dtype=float)
        phases = np.asarray(stim.phases, dtype=float)
        norm = np.linalg.norm(amps)
        psi_0 = (amps * np.exp(1j * phases)) / (norm if norm > 0 else 1.0)

        Pi_S = np.diag(np.asarray(mask, dtype=complex))
        M_eff = Pi_S + self.eta_loop * (Pi_S @ self.R_feedback @ Pi_S)
        psi_pre = M_eff @ psi_0

        rho_pre = np.outer(psi_pre, np.conj(psi_pre))

        decay = float(np.exp(-self.gamma_dephase_per_ms * stim.T_ms))
        dephase_mask = np.full((3, 3), decay, dtype=float)
        np.fill_diagonal(dephase_mask, 1.0)
        rho_deph = rho_pre * dephase_mask

        rho_out = self.U @ rho_deph @ self.U.conj().T
        q_S = float(np.real(rho_out[self.readout_mode, self.readout_mode]))
        return max(q_S, 0.0)

    def simulate_condition(
        self,
        mask: tuple[int, int, int],
        stim: StimulusConfig,
        n_trials: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        q_S = self.born_intensity(mask, stim)
        lam = self.baseline_spikes + self.gain_spikes * (q_S / (1.0 + self.eps_sat * q_S))

        if self.t_ref_ms > 0.0:
            # Non-paralyzable renewal process with absolute refractory dead time t_ref_ms over T_ms
            rate_per_ms = lam / stim.T_ms
            t = np.zeros(n_trials, dtype=float)
            counts = np.zeros(n_trials, dtype=int)
            active = np.ones(n_trials, dtype=bool)
            while np.any(active):
                dt = rng.exponential(scale=1.0 / max(rate_per_ms, 1e-9), size=int(np.sum(active)))
                t_act = t[active] + dt
                within = t_act <= stim.T_ms
                idx_act = np.flatnonzero(active)
                hit_idx = idx_act[within]
                counts[hit_idx] += 1
                t[hit_idx] = t_act[within] + self.t_ref_ms
                active[idx_act[~within]] = False
                active[hit_idx] = t[hit_idx] < stim.T_ms
            base_counts = counts
        else:
            base_counts = rng.poisson(lam=lam, size=n_trials)

        if self.p_burst > 0.0:
            # Compound Poisson bursting (each initiating event triggers 0..2 extra burst spikes; Fano > 1)
            extra = rng.binomial(2 * base_counts, self.p_burst)
            return base_counts + extra
        return base_counts
