"""Countermeasures: eigenvalue jamming detector, null steering, radar-equation plausibility check."""
from dataclasses import dataclass
from typing import List
import numpy as np

from .config import Config, steering


def spatial_covariance(Y: np.ndarray) -> np.ndarray:
    """Sample spatial covariance R = E[y y^H] over all resource elements. Y shape (N, M, K)."""
    s = Y.reshape(-1, Y.shape[-1])
    return (s.T @ np.conj(s)) / s.shape[0]


@dataclass
class JammerReport:
    detected: bool
    ratio_db: float          # dominant eigenvalue / mean of the others
    u: np.ndarray            # dominant eigenvector (jammer spatial signature)


def eigen_jammer_detector(Y: np.ndarray, threshold_db: float = 3.0) -> JammerReport:
    """Noise only: all eigenvalues ~ 1. A directional jammer adds one eigenvalue ~ 1 + K * JNR."""
    R = spatial_covariance(Y)
    lam, U = np.linalg.eigh(R)
    ratio = lam[-1] / np.mean(lam[:-1])
    ratio_db = 10 * np.log10(ratio)
    return JammerReport(ratio_db > threshold_db, float(ratio_db), U[:, -1])


def theoretical_ratio_db(jnr_db, n_ant: int):
    return 10 * np.log10(1 + n_ant * 10 ** (np.asarray(jnr_db) / 10))


def null_steering_weights(cfg: Config, look_deg: float, u_jam: np.ndarray) -> np.ndarray:
    """Beam toward look_deg projected on the subspace orthogonal to the jammer: w = (I - u u^H) a."""
    a = steering(look_deg, cfg.n_ant)
    P = np.eye(cfg.n_ant) - np.outer(u_jam, np.conj(u_jam))
    return P @ a


def null_depth_db(cfg: Config, w: np.ndarray, jam_deg: float) -> float:
    """Array response toward the jammer relative to the response toward broadside of the same weights."""
    a_j = steering(jam_deg, cfg.n_ant)
    return 20 * np.log10(np.abs(np.conj(w) @ a_j) / np.linalg.norm(w) / np.sqrt(cfg.n_ant) + 1e-15)


@dataclass
class RadarEquation:
    """Two-way echo power falls as 1/R^4: SNR(R) = snr_ref + 40 log10(R_ref / R).

    A repeater only pays the one-way 1/R^2 loss, so it can look far stronger than any real
    echo at the range it claims. Returns stronger than the radar equation allows are suspicious.
    """
    snr_ref_db: float        # map SNR of the reference target (largest cross-section expected)
    r_ref: float
    margin_db: float = 6.0

    def max_plausible_db(self, range_m: float) -> float:
        return self.snr_ref_db + 40 * np.log10(self.r_ref / max(range_m, 1.0)) + self.margin_db

    def is_plausible(self, range_m: float, snr_db: float) -> bool:
        return snr_db <= self.max_plausible_db(range_m)


def plausibility_filter(dets: List, model: RadarEquation) -> List:
    return [d for d in dets if model.is_plausible(d.range_m, d.snr_db)]
