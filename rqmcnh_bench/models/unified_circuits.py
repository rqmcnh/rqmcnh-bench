from __future__ import annotations
import numpy as np

from rqmcnh_bench.models.base import SORKIN_MASKS, StimulusConfig
from rqmcnh_bench.models.model_a_linear import CommutingLinearModel
from rqmcnh_bench.models.model_c_qmc import NoisySingleModeQMCModel
from rqmcnh_bench.models.kcbs_models import KCBSFiveModeQMCModel, NonContextualJointModel


class UnifiedLinearFilterCircuit:
    """Unified H0 benchmark: uncoupled linear Poisson filter bank (Lever 1)
    paired with a static context-independent joint readout (Lever 2)."""

    def __init__(self, weights: tuple[float, float, float] = (45.0, 45.0, 45.0), baseline_hz: float = 30.0) -> None:
        self._l1 = CommutingLinearModel(weights=weights, baseline_hz=baseline_hz, mode="envelope")
        self._l2 = NonContextualJointModel(noise_flip=0.0)

    def run_sorkin_battery(
        self, stim: StimulusConfig, n_trials: int, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        return self._l1.run_sorkin_battery(stim=stim, n_trials=n_trials, rng=rng)

    def run_kcbs_battery(self, n_trials: int, rng: np.random.Generator) -> dict[int, np.ndarray]:
        return self._l2.run_kcbs_battery(n_trials=n_trials, rng=rng)


class UnifiedBiophysicalWTACircuit:
    """Single unified 5-neuron conductance-based biophysical microcircuit using
    unconditionally stable exponential-Euler integration.

    Executes BOTH Lever 1 (Sorkin) and Lever 2 (CbD-KCBS) on the exact same
    membrane, Tsodyks-Markram depression, NMDA supralinearity, feedforward
    shunting, and spike-triggered lateral-inhibition parameters:
      - B1 (Asymmetric Adaptive): g_wta_sym = 0, g_inhib_asym > 0, drive_asym > 0
      - B2* (Sub-Tsirelson WTA) : g_wta_sym = 0.32, g_inhib_asym = 0, drive_asym = 0
      - B2 (Super-Quantum WTA)  : g_wta_sym = 1.20, g_inhib_asym = 0, drive_asym = 0
    """

    def __init__(
        self,
        g_bar: tuple[float, float, float] = (0.08, 0.08, 0.08),
        c_shunt: float = 0.45,
        g_wta_sym: float = 0.0,
        g_inhib_asym: float = 0.0,
        g_drive_kcbs: float = 0.044,
        drive_asym: float = 0.0,
        tau_inh_ms: float = 15.0,
        C_m: float = 1.0,
        g_L: float = 0.1,
        E_L: float = -65.0,
        E_exc: float = 0.0,
        E_inh: float = -75.0,
        alpha_nmda: float = 0.40,
        nmda_beta: float = 0.28,
        nmda_gamma: float = 0.062,
        tau_rec_ms: float = 40.0,
        U_dep: float = 0.15,
        sigma_v: float = 1.6,
        lambda_max_hz: float = 350.0,
        V_theta: float = -52.0,
        delta_V: float = 3.0,
        T_ms: float = 15.0,
        dt_ms: float = 0.1,
    ) -> None:
        self.g_bar = np.asarray(g_bar, dtype=float)
        self.c_shunt = c_shunt
        self.g_wta_sym = g_wta_sym
        self.g_inhib_asym = g_inhib_asym
        self.g_drive_kcbs = g_drive_kcbs
        self.drive_asym = drive_asym
        self.tau_inh_ms = tau_inh_ms
        self.C_m = C_m
        self.g_L = g_L
        self.E_L = E_L
        self.E_exc = E_exc
        self.E_inh = E_inh
        self.alpha_nmda = alpha_nmda
        self.nmda_beta = nmda_beta
        self.nmda_gamma = nmda_gamma
        self.tau_rec_ms = tau_rec_ms
        self.U_dep = U_dep
        self.sigma_v = sigma_v
        self.lambda_max_hz = lambda_max_hz
        self.V_theta = V_theta
        self.delta_V = delta_V
        self.T_ms = T_ms
        self.dt_ms = dt_ms

    def _exp_euler_step(
        self,
        V: np.ndarray,
        g_exc: np.ndarray | float,
        g_inh: np.ndarray | float,
        dt_ms: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        V_clip = np.clip(V, -90.0, 20.0)
        phi = self.alpha_nmda / (1.0 + self.nmda_beta * np.exp(-self.nmda_gamma * V_clip))
        g_e_eff = g_exc * (1.0 + phi)
        g_tot = self.g_L + g_e_eff + g_inh
        V_inf = (self.g_L * self.E_L + g_e_eff * self.E_exc + g_inh * self.E_inh) / g_tot
        decay = np.exp(-g_tot * dt_ms / self.C_m)
        noise = self.sigma_v * np.sqrt(dt_ms) * rng.standard_normal(V.shape)
        return V_inf + (V - V_inf) * decay + noise

    def _hazard_rate(self, V: np.ndarray) -> np.ndarray:
        arg = np.clip(-(V - self.V_theta) / self.delta_V, -40.0, 40.0)
        return self.lambda_max_hz / (1.0 + np.exp(arg))

    def simulate_sorkin_condition(
        self,
        mask: tuple[int, int, int],
        stim: StimulusConfig,
        n_trials: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Lever 1 Sorkin readout on unit 0 embedded in the coupled biophysical circuit."""
        n_steps = int(round(stim.T_ms / self.dt_ms))
        t_ms = np.arange(n_steps) * self.dt_ms
        dt_ms = self.dt_ms
        dt_s = dt_ms * 1e-3
        env = 0.5 * (1.0 - np.cos(2.0 * np.pi * t_ms / stim.T_ms))

        m = np.asarray(mask, dtype=float)
        amps = np.asarray(stim.amps, dtype=float)
        phases = np.asarray(stim.phases, dtype=float)
        omega_ms = 2.0 * np.pi * stim.freq_hz * 1e-3

        raw_drive = np.zeros((3, n_steps), dtype=float)
        for k in range(3):
            if m[k] > 0.0:
                raw_drive[k] = (
                    self.g_bar[k]
                    * amps[k]
                    * env
                    * 0.5
                    * (1.0 + 0.85 * np.cos(omega_ms * t_ms + phases[k]))
                )

        g_eff = np.zeros_like(raw_drive)
        u = np.ones(3, dtype=float)
        for i in range(n_steps):
            g_step = raw_drive[:, i] * u
            g_eff[:, i] = g_step
            du = ((1.0 - u) / self.tau_rec_ms - self.U_dep * g_step * u) * dt_ms
            u = np.clip(u + du, 0.0, 1.0)

        g_exc_total = np.sum(g_eff, axis=0)
        g_shunt_total = self.c_shunt * g_exc_total

        V0 = np.full(n_trials, self.E_L, dtype=float)
        V1 = np.full(n_trials, self.E_L, dtype=float)
        g_lat0 = np.zeros(n_trials, dtype=float)
        g_lat1 = np.zeros(n_trials, dtype=float)
        decay_inh = np.exp(-dt_ms / self.tau_inh_ms)
        spike_counts_0 = np.zeros(n_trials, dtype=int)

        for i in range(n_steps):
            ge = g_exc_total[i]
            gs = g_shunt_total[i]
            V0 = self._exp_euler_step(V0, ge, gs + g_lat0, dt_ms, rng)
            V1 = self._exp_euler_step(V1, 0.35 * ge, 0.35 * gs + g_lat1, dt_ms, rng)

            sp0 = rng.poisson(self._hazard_rate(V0) * dt_s)
            sp1 = rng.poisson(self._hazard_rate(V1) * dt_s)
            spike_counts_0 += sp0

            g_lat0 = g_lat0 * decay_inh + self.g_wta_sym * sp1
            g_lat1 = g_lat1 * decay_inh + (self.g_wta_sym + self.g_inhib_asym) * sp0

        return spike_counts_0

    def run_sorkin_battery(
        self, stim: StimulusConfig, n_trials: int, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        return {
            key: self.simulate_sorkin_condition(mask, stim, n_trials, rng)
            for key, mask in SORKIN_MASKS.items()
        }

    def simulate_kcbs_context(
        self, context_idx: int, n_trials: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Lever 2 CbD-KCBS readout on competing pair (k, k+1) in the same circuit."""
        n_steps = int(round(self.T_ms / self.dt_ms))
        dt_ms = self.dt_ms
        dt_s = dt_ms * 1e-3
        decay_inh = np.exp(-dt_ms / self.tau_inh_ms)

        ge_a = self.g_drive_kcbs + self.drive_asym
        ge_b = self.g_drive_kcbs - self.drive_asym
        gs_a = self.c_shunt * ge_a
        gs_b = self.c_shunt * ge_b

        Va = self.E_L + rng.normal(0.0, 2.0, size=n_trials)
        Vb = self.E_L + rng.normal(0.0, 2.0, size=n_trials)
        g_lat_a = np.zeros(n_trials, dtype=float)
        g_lat_b = np.zeros(n_trials, dtype=float)
        sp_tot_a = np.zeros(n_trials, dtype=int)
        sp_tot_b = np.zeros(n_trials, dtype=int)

        for _ in range(n_steps):
            Va = self._exp_euler_step(Va, ge_a, gs_a + g_lat_a, dt_ms, rng)
            Vb = self._exp_euler_step(Vb, ge_b, gs_b + g_lat_b, dt_ms, rng)

            spa = rng.poisson(self._hazard_rate(Va) * dt_s)
            spb = rng.poisson(self._hazard_rate(Vb) * dt_s)
            sp_tot_a += spa
            sp_tot_b += spb

            g_lat_a = g_lat_a * decay_inh + self.g_wta_sym * spb
            g_lat_b = g_lat_b * decay_inh + (self.g_wta_sym + self.g_inhib_asym) * spa

        r1 = np.where(sp_tot_a >= 1, 1, -1)
        r2 = np.where(sp_tot_b >= 1, 1, -1)
        return np.column_stack([r1, r2])

    def run_kcbs_battery(self, n_trials: int, rng: np.random.Generator) -> dict[int, np.ndarray]:
        return {k: self.simulate_kcbs_context(k, n_trials, rng) for k in range(5)}


class UnifiedSingleModeQMCCircuit:
    """Single unified C^5 single-mode QMC circuit resolving the macroscopic exclusivity paradox:
      - Lever 1 (Sorkin): unconditioned Poisson spike counts on the 3-mode active subspace (I_ABC = 0).
      - Lever 2 (CbD-KCBS): competing-risks first-spike population race across 5 independent
        Poisson units with unitary-conserved total rate sum_j lambda_j = G_pop (P_11 = 0 with
        zero lateral inhibitory signaling between ports)."""

    def __init__(
        self,
        gain_spikes: float = 2.5,
        baseline_spikes: float = 0.45,
        G_pop_kcbs: float = 6.0,
        T_ms: float = 15.0,
        gamma_dephase_per_ms: float = 0.005,
        dephase_mode: str = "physical_5mode",
        basis_drift_rad: float = 0.0,
        p_dark: float = 0.0,
    ) -> None:
        self.G_pop_kcbs = G_pop_kcbs
        self.T_ms = T_ms
        self.p_dark = p_dark
        self._sorkin_core = NoisySingleModeQMCModel(
            gain_spikes=gain_spikes,
            baseline_spikes=baseline_spikes,
            gamma_dephase_per_ms=gamma_dephase_per_ms,
            eta_loop=0.0,
            eps_sat=0.0,
        )
        self._kcbs_core = KCBSFiveModeQMCModel(
            T_ms=T_ms,
            gamma_dephase_per_ms=gamma_dephase_per_ms,
            dephase_mode=dephase_mode,
            basis_drift_rad=basis_drift_rad,
            p_dark=0.0,
        )

    def run_sorkin_battery(
        self, stim: StimulusConfig, n_trials: int, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        return self._sorkin_core.run_sorkin_battery(stim=stim, n_trials=n_trials, rng=rng)

    def simulate_kcbs_context(
        self, context_idx: int, n_trials: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Competing exponential waiting times T_j ~ Exp(G_pop * q_j) over normalized window [0, 1]."""
        q1, q2, q_orth = self._kcbs_core.context_born_probs(context_idx)
        rates = np.array([q1, q2, q_orth], dtype=float) * self.G_pop_kcbs

        times = np.full((n_trials, 3), np.inf, dtype=float)
        for j in range(3):
            if rates[j] > 1e-12:
                times[:, j] = rng.exponential(scale=1.0 / rates[j], size=n_trials)

        min_time = np.min(times, axis=1)
        winner = np.argmin(times, axis=1)
        fired = min_time <= 1.0

        e1 = (fired & (winner == 0)).astype(int)
        e2 = (fired & (winner == 1)).astype(int)

        if self.p_dark > 0.0:
            d1 = (rng.random(n_trials) < self.p_dark).astype(int)
            d2 = (rng.random(n_trials) < self.p_dark).astype(int)
            e1 = np.maximum(e1, d1)
            e2 = np.maximum(e2, d2)

        return np.column_stack([2 * e1 - 1, 2 * e2 - 1])

    def run_kcbs_battery(self, n_trials: int, rng: np.random.Generator) -> dict[int, np.ndarray]:
        return {k: self.simulate_kcbs_context(k, n_trials, rng) for k in range(5)}
