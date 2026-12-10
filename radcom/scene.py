"""Scene: point targets, a barrage jammer and a repeater spoofer.

All powers are per resource element (RE) and per antenna, relative to unit noise power,
so `snr_db` / `jnr_db` are SNR / JNR per RE before any processing gain.
"""
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

from .config import Config, C, steering


@dataclass
class Target:
    range_m: float
    velocity: float          # radial velocity (m/s), positive = receding
    angle_deg: float
    snr_db: float            # echo SNR per RE per antenna


@dataclass
class Jammer:
    angle_deg: float
    jnr_db: float            # jammer-to-noise ratio per RE per antenna


@dataclass
class Spoofer:
    """Repeater that re-transmits the radar waveform with a false delay / Doppler."""
    angle_deg: float
    false_range_m: float
    false_velocity: float
    snr_db: float


@dataclass
class Scene:
    targets: List[Target] = field(default_factory=list)
    jammer: Optional[Jammer] = None
    spoofer: Optional[Spoofer] = None


def _echo(cfg: Config, X, range_m, velocity, angle_deg, snr_db, rng):
    n = np.arange(cfg.n_sc)[:, None, None]
    m = np.arange(cfg.n_sym)[None, :, None]
    tau = 2.0 * range_m / C
    fd = 2.0 * velocity / cfg.wavelength
    amp = np.sqrt(10 ** (snr_db / 10)) * np.exp(1j * rng.uniform(0, 2 * np.pi))
    a = steering(angle_deg, cfg.n_ant)[None, None, :]
    return amp * X[:, :, None] * np.exp(-2j * np.pi * n * cfg.df * tau) \
        * np.exp(2j * np.pi * m * cfg.t_sym * fd) * a


def radar_rx(cfg: Config, X: np.ndarray, scene: Scene, rng: np.random.Generator) -> np.ndarray:
    """Received radar cube Y[n, m, k] at the base station (frequency domain)."""
    shape = (cfg.n_sc, cfg.n_sym, cfg.n_ant)
    Y = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
    for t in scene.targets:
        Y += _echo(cfg, X, t.range_m, t.velocity, t.angle_deg, t.snr_db, rng)
    if scene.spoofer is not None:
        s = scene.spoofer
        Y += _echo(cfg, X, s.false_range_m, s.false_velocity, s.angle_deg, s.snr_db, rng)
    if scene.jammer is not None:
        j = scene.jammer
        w = (rng.standard_normal(shape[:2]) + 1j * rng.standard_normal(shape[:2])) / np.sqrt(2)
        Y += np.sqrt(10 ** (j.jnr_db / 10)) * w[:, :, None] * steering(j.angle_deg, cfg.n_ant)[None, None, :]
    return Y


def comm_rx(X: np.ndarray, snr_db: float, sjr_db: Optional[float], rng: np.random.Generator) -> np.ndarray:
    """Downlink received grid at a single-antenna user (perfect CSI, flat channel).

    snr_db: signal-to-noise ratio per RE; sjr_db: signal-to-jammer ratio per RE (None = no jammer).
    The signal has unit power; noise and jammer powers are scaled accordingly.
    """
    shape = X.shape
    noise = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
    Y = X + noise * np.sqrt(10 ** (-snr_db / 10))
    if sjr_db is not None:
        jam = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
        Y = Y + jam * np.sqrt(10 ** (-sjr_db / 10))
    return Y
