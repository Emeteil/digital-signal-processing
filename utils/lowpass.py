from typing import Callable
import numpy as np


def get_lowpass_impulse_response(
    fc: float,
    t0: float,
    h0: float = 1
) -> Callable[[np.ndarray], np.ndarray]:
    """h(t) = H0 * 2fc * sinc(2fc(t - t0))"""
    def h(t: np.ndarray) -> np.ndarray:
        return h0 * 2 * fc * np.sinc(2 * fc * (t - t0))

    return h
