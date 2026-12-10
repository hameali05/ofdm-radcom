"""Constant-velocity Kalman tracker on (range, velocity) with gated, strongest-return association."""
from typing import List, Optional
import numpy as np

GATE_CHI2_2DOF_99 = 9.21


class KalmanTracker:
    def __init__(self, r0: float, v0: float, dt: float, sigma_r=2.0, sigma_v=4.0, q_acc=8.0):
        self.x = np.array([r0, v0], dtype=float)
        self.P = np.diag([sigma_r ** 2, sigma_v ** 2]) * 4
        self.F = np.array([[1.0, dt], [0.0, 1.0]])
        self.Q = q_acc ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        self.H = np.eye(2)
        self.R = np.diag([sigma_r ** 2, sigma_v ** 2])

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def gate(self, z: np.ndarray) -> float:
        S = self.H @ self.P @ self.H.T + self.R
        nu = z - self.H @ self.x
        return float(nu @ np.linalg.solve(S, nu))

    def update(self, z: np.ndarray):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(2) - K @ self.H) @ self.P

    def step(self, dets: List, plausibility=None) -> Optional[object]:
        """Predict, keep returns inside the gate (and plausible if a check is given), take the strongest."""
        self.predict()
        cands = [d for d in dets if self.gate(np.array([d.range_m, d.velocity])) < GATE_CHI2_2DOF_99]
        if plausibility is not None:
            cands = [d for d in cands if plausibility.is_plausible(d.range_m, d.snr_db)]
        if not cands:
            return None
        best = max(cands, key=lambda d: d.snr_db)
        self.update(np.array([best.range_m, best.velocity]))
        return best
