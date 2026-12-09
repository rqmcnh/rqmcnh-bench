from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np

SORKIN_MASKS: dict[str, tuple[int, int, int]] = {
    "0":   (0, 0, 0),
    "A":   (1, 0, 0),
    "B":   (0, 1, 0),
    "C":   (0, 0, 1),
    "AB":  (1, 1, 0),
    "BC":  (0, 1, 1),
    "CA":  (1, 0, 1),
    "ABC": (1, 1, 1),
}

@dataclass(frozen=True)
class StimulusConfig:
    amps: tuple[float, float, float] = (1.0, 1.0, 1.0)
    phases: tuple[float, float, float] = (0.0, np.pi / 3, 2 * np.pi / 3)
    freq_hz: float = 600.0
    T_ms: float = 15.0
    dt_ms: float = 0.05

    def time_grid(self) -> np.ndarray:
        n_steps = int(round(self.T_ms / self.dt_ms))
        return np.arange(n_steps) * self.dt_ms

    def envelope(self, t_ms: np.ndarray) -> np.ndarray:
        return 0.5 * (1.0 - np.cos(2.0 * np.pi * t_ms / self.T_ms))

class NeuralCircuitModel(ABC):
    @abstractmethod
    def simulate_condition(
        self,
        mask: tuple[int, int, int],
        stim: StimulusConfig,
        n_trials: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        ...

    def run_sorkin_battery(
        self,
        stim: StimulusConfig,
        n_trials: int,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        return {
            key: self.simulate_condition(mask, stim, n_trials, rng)
            for key, mask in SORKIN_MASKS.items()
        }
