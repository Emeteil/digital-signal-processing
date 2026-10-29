from typing import Callable
import numpy as np


def get_rc_impulse_response(rc: float) -> Callable[[np.ndarray], np.ndarray]:
    """h(t) = 1/RC * exp(-t/RC) при t >= 0, иначе 0"""
    def h(t: np.ndarray) -> np.ndarray:
        return np.where(t >= 0, np.exp(-t / rc) / rc, 0.0)

    return h


def get_rc_frequency_response(rc: float, f: np.ndarray | float) -> np.ndarray:
    """H(jw) = 1 / (1 + jwRC), w = 2 * pi * f"""
    w = 2 * np.pi * f
    return 1 / (1 + 1j * w * rc)


def get_rc_magnitude(rc: float, f: np.ndarray | float) -> np.ndarray:
    """|H(jw)| = 1 / sqrt(1 + (wRC)^2)"""
    w = 2 * np.pi * f
    return 1 / np.sqrt(1 + (w * rc) ** 2)


def get_rc_phase(rc: float, f: np.ndarray | float) -> np.ndarray:
    """phi(w) = -arctg(wRC)"""
    w = 2 * np.pi * f
    return -np.arctan(w * rc)
