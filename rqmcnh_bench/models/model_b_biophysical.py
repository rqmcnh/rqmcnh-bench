import numpy as np
from .base import NeuralCircuitModel, StimulusConfig


class BiophysicalNonlinearModel(NeuralCircuitModel):
    def __init__(
        self,
        C_m: float = 1.0,
        g_L: float = 0.1,
        E_L: float = -65.0,
        E_exc: float = 0.0,
        E_inh: float = -70.0,
        g_bar: tuple[float, float, float] = (0.045, 0.045, 0.045),
        c_shunt: float = 0.35,
        mod_depth: float = 0.85,
        alpha_nmda: float = 0.40,
        nmda_beta: float = 0.28,
        nmda_gamma: float = 0.062,
        tau_rec_ms: float = 40.0,
        U_dep: float = 0.15,
        sigma_v: float = 1.2,
        lambda_max_hz: float = 250.0,
        V_theta: float = -52.0,
        delta_V: float = 3.5,
        t_ref_ms: float = 0.0,
        p_burst: float = 0.0,
    ) -> None:
        self.C_m = C_m
        self.g_L = g_L
        self.E_L = E_L
        self.E_exc = E_exc
        self.E_inh = E_inh
        self.g_bar = np.asarray(g_bar, dtype=float)
        self.c_shunt = c_shunt
        self.mod_depth = mod_depth
        self.alpha_nmda = alpha_nmda
        self.nmda_beta = nmda_beta
        self.nmda_gamma = nmda_gamma
        self.tau_rec_ms = tau_rec_ms
        self.U_dep = U_dep
        self.sigma_v = sigma_v
        self.lambda_max_hz = lambda_max_hz
        self.V_theta = V_theta
        self.delta_V = delta_V
        self.t_ref_ms = t_ref_ms
        self.p_burst = p_burst

    def simulate_condition(
        self,
        mask: tuple[int, int, int],
        stim: StimulusConfig,
        n_trials: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        t_ms = stim.time_grid()
        dt_ms = stim.dt_ms
        dt_s = dt_ms * 1e-3
        sqrt_dt = np.sqrt(dt_ms)
        env = stim.envelope(t_ms)

        m = np.asarray(mask, dtype=float)
        amps = np.asarray(stim.amps, dtype=float)
        phases = np.asarray(stim.phases, dtype=float)

        omega_ms = 2.0 * np.pi * stim.freq_hz * 1e-3
        raw_drive = np.zeros((3, len(t_ms)), dtype=float)
        for k in range(3):
            if m[k] > 0.0:
                raw_drive[k] = (
                    self.g_bar[k]
                    * amps[k]
                    * env
                    * 0.5
                    * (1.0 + self.mod_depth * np.cos(omega_ms * t_ms + phases[k]))
                )

        g_eff = np.zeros_like(raw_drive)
        u = np.ones(3, dtype=float)
        for i in range(len(t_ms)):
            g_step = raw_drive[:, i] * u
            g_eff[:, i] = g_step
            du = ((1.0 - u) / self.tau_rec_ms - self.U_dep * g_step * u) * dt_ms
            u = np.clip(u + du, 0.0, 1.0)

        g_exc_total = np.sum(g_eff, axis=0)
        g_shunt_total = self.c_shunt * g_exc_total

        V = np.full(n_trials, self.E_L, dtype=float)
        use_step_spiking = (self.t_ref_ms > 0.0) or (self.p_burst > 0.0)
        if use_step_spiking:
            ref_steps = int(round(self.t_ref_ms / dt_ms))
            ref_rem = np.zeros(n_trials, dtype=int)
            counts = np.zeros(n_trials, dtype=int)
        else:
            integrated_rate = np.zeros(n_trials, dtype=float)

        for i in range(len(t_ms)):
            phi_nmda = self.alpha_nmda / (1.0 + self.nmda_beta * np.exp(-self.nmda_gamma * V))
            g_e = g_exc_total[i]
            g_s = g_shunt_total[i]

            I_ion = (
                -self.g_L * (V - self.E_L)
                + g_e * (1.0 + phi_nmda) * (self.E_exc - V)
                + g_s * (self.E_inh - V)
            )
            noise = self.sigma_v * sqrt_dt * rng.standard_normal(n_trials)
            V = V + (I_ion / self.C_m) * dt_ms + noise

            rate_hz = self.lambda_max_hz / (1.0 + np.exp(-(V - self.V_theta) / self.delta_V))
            if use_step_spiking:
                active = ref_rem == 0
                p_fire = np.where(active, 1.0 - np.exp(-rate_hz * dt_s), 0.0)
                fired = rng.random(n_trials) < p_fire
                if self.p_burst > 0.0:
                    # Geometric burst multiplicity (1 + extra burst spikes with prob p_burst) -> Fano > 1
                    extra = np.where(fired, rng.binomial(2, self.p_burst, size=n_trials), 0)
                    counts += fired.astype(int) + extra
                else:
                    counts += fired.astype(int)
                ref_rem = np.where(fired, ref_steps, np.maximum(0, ref_rem - 1))
            else:
                integrated_rate += rate_hz * dt_s

        if use_step_spiking:
            return counts
        return rng.poisson(lam=integrated_rate)
