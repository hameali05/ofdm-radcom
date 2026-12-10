"""System parameters of the OFDM RadCom (ISAC) simulator and derived radar resolutions."""
from dataclasses import dataclass
import numpy as np

C = 299_792_458.0  # speed of light (m/s)


@dataclass(frozen=True)
class Config:
    fc: float = 28e9            # carrier frequency (Hz), 5G NR FR2
    df: float = 120e3           # subcarrier spacing (Hz), numerology mu = 3
    n_sc: int = 256             # number of subcarriers N
    n_sym: int = 64             # number of OFDM symbols M per frame
    cp_ratio: float = 0.07      # cyclic prefix length / useful symbol length
    n_ant: int = 8              # elements of the half-wavelength ULA
    pfa: float = 1e-6           # CFAR false-alarm probability

    @property
    def wavelength(self) -> float:
        return C / self.fc

    @property
    def bandwidth(self) -> float:
        return self.n_sc * self.df

    @property
    def t_sym(self) -> float:
        """OFDM symbol duration including cyclic prefix."""
        return (1.0 + self.cp_ratio) / self.df

    @property
    def range_res(self) -> float:
        return C / (2.0 * self.bandwidth)

    @property
    def range_max(self) -> float:
        return C / (2.0 * self.df)

    @property
    def vel_res(self) -> float:
        return self.wavelength / (2.0 * self.n_sym * self.t_sym)

    @property
    def vel_max(self) -> float:
        return self.wavelength / (4.0 * self.t_sym)

    def summary(self) -> str:
        return (f"fc={self.fc/1e9:.0f} GHz, df={self.df/1e3:.0f} kHz, N={self.n_sc}, M={self.n_sym}, "
                f"K={self.n_ant} | range res {self.range_res:.2f} m (max {self.range_max:.0f} m), "
                f"velocity res {self.vel_res:.2f} m/s (max +/-{self.vel_max:.0f} m/s)")


DEFAULT = Config()


def steering(theta_deg, n_ant: int) -> np.ndarray:
    """Half-wavelength ULA steering vector(s). Shape (n_ant,) or (n_ant, len(theta))."""
    th = np.deg2rad(np.atleast_1d(theta_deg))
    k = np.arange(n_ant)[:, None]
    a = np.exp(1j * np.pi * k * np.sin(th)[None, :])
    return a[:, 0] if np.ndim(theta_deg) == 0 else a
