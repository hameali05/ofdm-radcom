"""Radar receiver chain: channel estimate -> beamforming -> range-Doppler map -> CA-CFAR -> angle."""
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from scipy.ndimage import convolve, maximum_filter

from .config import Config, steering


@dataclass
class Detection:
    range_m: float
    velocity: float
    angle_deg: float
    snr_db: float            # peak power above the noise floor of the map (dB)
    cell: tuple


def channel_estimate(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Remove the random data: element-wise division by the known transmitted symbols."""
    return Y / X[:, :, None]


def beamform(H: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Combine the antennas with weights w (normalised to unit norm)."""
    w = w / np.linalg.norm(w)
    return H @ np.conj(w)


def _windows(cfg: Config):
    return np.hanning(cfg.n_sc)[:, None], np.hanning(cfg.n_sym)[None, :]


def range_doppler_cube(cfg: Config, H: np.ndarray) -> np.ndarray:
    """Per-antenna range-Doppler transform of the channel estimate. Shape (n_range, n_doppler, K)."""
    wn, wm = _windows(cfg)
    Z = H * (wn * wm)[:, :, None]
    Z = np.fft.ifft(Z, axis=0) * cfg.n_sc          # range profile (delay)
    Z = np.fft.fftshift(np.fft.fft(Z, axis=1), axes=1)  # Doppler
    noise_gain = np.sum(wn ** 2) * np.sum(wm ** 2)
    return Z / np.sqrt(noise_gain)                  # unit noise power per cell and antenna


def range_doppler_map(cfg: Config, H: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Power range-Doppler map after beamforming, normalised so the noise floor is 1."""
    z = beamform(H, w)
    wn, wm = _windows(cfg)
    Z = z * wn * wm
    Z = np.fft.ifft(Z, axis=0) * cfg.n_sc
    Z = np.fft.fftshift(np.fft.fft(Z, axis=1), axes=1)
    return np.abs(Z) ** 2 / (np.sum(wn ** 2) * np.sum(wm ** 2))


def processing_gain_db(cfg: Config) -> float:
    """Coherent gain of the 2D windowed FFT for a point target (without array gain)."""
    wn, wm = _windows(cfg)
    return 10 * np.log10(np.sum(wn) ** 2 * np.sum(wm) ** 2 / (np.sum(wn ** 2) * np.sum(wm ** 2)))


def ca_cfar(P: np.ndarray, pfa: float, guard=(2, 2), train=(6, 4)) -> np.ndarray:
    """2D cell-averaging CFAR on a power map. Returns a boolean detection mask (local maxima only)."""
    gr, gd = guard
    tr, td = train
    kernel = np.ones((2 * (gr + tr) + 1, 2 * (gd + td) + 1))
    kernel[tr:tr + 2 * gr + 1, td:td + 2 * gd + 1] = 0.0
    n_train = kernel.sum()
    noise = convolve(P, kernel, mode="wrap") / n_train
    alpha = n_train * (pfa ** (-1.0 / n_train) - 1.0)
    above = P > alpha * noise
    peaks = P == maximum_filter(P, size=(5, 5), mode="wrap")
    return above & peaks


def _parabolic(y_m, y_0, y_p) -> float:
    den = y_m - 2 * y_0 + y_p
    return 0.0 if den == 0 else 0.5 * (y_m - y_p) / den


def cell_to_range_velocity(cfg: Config, P: np.ndarray, r: int, d: int):
    """Sub-cell estimate by parabolic interpolation of the log-power around the peak."""
    nr, nd = P.shape
    L = 10 * np.log10(P + 1e-12)
    dr = _parabolic(L[(r - 1) % nr, d], L[r, d], L[(r + 1) % nr, d])
    dd = _parabolic(L[r, (d - 1) % nd], L[r, d], L[r, (d + 1) % nd])
    rng_m = (r + dr) * cfg.range_res
    vel = (d + dd - nd // 2) * cfg.vel_res
    return rng_m, vel


def estimate_angle(cfg: Config, v: np.ndarray, u_jam: Optional[np.ndarray] = None,
                   grid=np.arange(-90.0, 90.01, 0.25)) -> float:
    """Angle of the spatial snapshot v (K,) by a beam scan.

    If a jammer eigenvector u_jam is given, the scan is done in the subspace orthogonal to it,
    so the jammer cannot capture the estimate.
    """
    A = steering(grid, cfg.n_ant)
    if u_jam is not None:
        Pp = np.eye(cfg.n_ant) - np.outer(u_jam, np.conj(u_jam))
        A = Pp @ A
        v = Pp @ v
    num = np.abs(np.conj(A).T @ v) ** 2
    den = np.sum(np.abs(A) ** 2, axis=0) + 1e-12
    return float(grid[np.argmax(num / den)])


def detect(cfg: Config, Y: np.ndarray, X: np.ndarray, look_deg: float,
           w: Optional[np.ndarray] = None, u_jam: Optional[np.ndarray] = None,
           max_range: Optional[float] = None) -> List[Detection]:
    """Full radar chain. w: beam weights (default: conventional beam toward look_deg)."""
    H = channel_estimate(Y, X)
    if w is None:
        w = steering(look_deg, cfg.n_ant)
    P = range_doppler_map(cfg, H, w)
    mask = ca_cfar(P, cfg.pfa)
    cube = None
    dets = []
    for r, d in zip(*np.nonzero(mask)):
        rng_m, vel = cell_to_range_velocity(cfg, P, r, d)
        if max_range is not None and rng_m > max_range:
            continue
        if cube is None:
            cube = range_doppler_cube(cfg, H)
        ang = estimate_angle(cfg, cube[r, d, :], u_jam)
        dets.append(Detection(rng_m, vel, ang, 10 * np.log10(P[r, d]), (int(r), int(d))))
    dets.sort(key=lambda x: -x.snr_db)
    return dets
