"""Detection matching, BER (simulated and theoretical), RMSE."""
import numpy as np
from scipy.special import erfc

from .config import Config


def match(cfg: Config, dets, true_range: float, true_vel: float, tol_cells: float = 2.0):
    """Return the detection closest to the truth within tol_cells resolution cells, or None."""
    best, best_d = None, np.inf
    for d in dets:
        dr = abs(d.range_m - true_range) / cfg.range_res
        dv = abs(d.velocity - true_vel) / cfg.vel_res
        if dr <= tol_cells and dv <= tol_cells and dr + dv < best_d:
            best, best_d = d, dr + dv
    return best


def ber(bits_tx: np.ndarray, bits_rx: np.ndarray) -> float:
    return float(np.mean(bits_tx != bits_rx))


def qpsk_ber_theory(sinr_db):
    """Gray QPSK, per-symbol SINR gamma: BER = Q(sqrt(gamma)) = 0.5 erfc(sqrt(gamma / 2))."""
    g = 10 ** (np.asarray(sinr_db) / 10)
    return 0.5 * erfc(np.sqrt(g / 2))


def sinr_db(snr_db, sjr_db):
    s = 10 ** (np.asarray(snr_db) / 10)
    j = 10 ** (np.asarray(sjr_db) / 10)
    return 10 * np.log10(1.0 / (1.0 / s + 1.0 / j))


def rmse(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")
