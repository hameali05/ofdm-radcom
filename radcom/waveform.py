"""QPSK symbols and OFDM frame generation (frequency-domain resource grid)."""
import numpy as np


def qpsk_bits_to_symbols(bits: np.ndarray) -> np.ndarray:
    """Gray-mapped QPSK with unit energy. bits shape (..., 2*n)."""
    b = bits.reshape(*bits.shape[:-1], -1, 2)
    return ((1 - 2 * b[..., 0]) + 1j * (1 - 2 * b[..., 1])) / np.sqrt(2)


def qpsk_symbols_to_bits(sym: np.ndarray) -> np.ndarray:
    bits = np.empty(sym.shape + (2,), dtype=np.int8)
    bits[..., 0] = (sym.real < 0)
    bits[..., 1] = (sym.imag < 0)
    return bits.reshape(*sym.shape[:-1], -1)


def random_frame(n_sc: int, n_sym: int, rng: np.random.Generator):
    """Random QPSK resource grid X[n, m] (subcarrier n, symbol m) and its bits."""
    bits = rng.integers(0, 2, size=(n_sym, 2 * n_sc), dtype=np.int8)
    X = qpsk_bits_to_symbols(bits).T  # (n_sc, n_sym)
    return X, bits


def ofdm_modulate(X: np.ndarray) -> np.ndarray:
    """Time-domain OFDM symbols (without CP), one column per symbol."""
    return np.fft.ifft(X, axis=0) * np.sqrt(X.shape[0])


def ofdm_demodulate(x: np.ndarray) -> np.ndarray:
    return np.fft.fft(x, axis=0) / np.sqrt(x.shape[0])
