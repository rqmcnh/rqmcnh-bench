import numpy as np
from .base import NeuralCircuitModel, StimulusConfig

_trapz = getattr(np, "trapezoid", np.trapz)

class CommutingLinearModel(NeuralCircuitModel):
    def __init__(
        self,
        weights: tuple[float, float, float] = (45.0, 45.0, 45.0),
        baseline_hz: float = 30.0,
        mode: str = "envelope",
    ) -> None:
        self.weights = np.asarray(weights, dtype=float)
        self.baseline_hz = baseline_hz
        self.mode = mode

    def simulate_condition(
        self,
        mask: tuple[int, int, int],
        stim: StimulusConfig,
        n_trials: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        t_ms = stim.time_grid()
        t_s = t_ms * 1e-3
        env = stim.envelope(t_ms)
        m = np.asarray(mask, dtype=float)
        amps = np.asarray(stim.amps, dtype=float)
        phases = np.asarray(stim.phases, dtype=float)

        rate_hz = np.full_like(t_s, self.baseline_hz)
        for k in range(3):
            if m[k] == 0.0:
                continue
            if self.mode == "envelope":
                drive = amps[k] * env
            elif self.mode == "signed":
                drive = amps[k] * env * np.cos(2.0 * np.pi * stim.freq_hz * t_s + phases[k])
            else:
                raise ValueError(f"Unknown mode: {self.mode}")
            rate_hz = rate_hz + self.weights[k] * drive

        if np.any(rate_hz < 0.0):
            raise ValueError("Signed linear mode crossed zero; clipping would violate H0 linearity.")

        expected_count = float(_trapz(rate_hz, t_s))
        return rng.poisson(lam=expected_count, size=n_trials)
