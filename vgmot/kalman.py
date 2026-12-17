"""Constant-velocity Kalman filter on (cx, cy, w, h), as used in BoT-SORT.

State = box centre, width, height and their velocities (8 numbers).
Every frame we *predict* where each box moves (constant velocity), then
*update* with the matched detection. Noise scales with box size, as in
DeepSORT / BoT-SORT, so large (near) people are allowed to move more pixels.
"""
from __future__ import annotations

import numpy as np


class KalmanFilterXYWH:
    ndim = 4

    def __init__(self, std_weight_position: float = 1.0 / 20, std_weight_velocity: float = 1.0 / 160):
        self._F = np.eye(2 * self.ndim)
        for i in range(self.ndim):
            self._F[i, self.ndim + i] = 1.0
        self._H = np.eye(self.ndim, 2 * self.ndim)
        self.std_pos = std_weight_position
        self.std_vel = std_weight_velocity

    def initiate(self, z: np.ndarray):
        z = np.asarray(z, dtype=float)
        mean = np.r_[z, np.zeros(self.ndim)]
        w, h = z[2], z[3]
        std = [2 * self.std_pos * w, 2 * self.std_pos * h, 2 * self.std_pos * w, 2 * self.std_pos * h,
               10 * self.std_vel * w, 10 * self.std_vel * h, 10 * self.std_vel * w, 10 * self.std_vel * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray):
        w, h = mean[2], mean[3]
        std = [self.std_pos * w, self.std_pos * h, self.std_pos * w, self.std_pos * h,
               self.std_vel * w, self.std_vel * h, self.std_vel * w, self.std_vel * h]
        Q = np.diag(np.square(std))
        mean = self._F @ mean
        cov = self._F @ cov @ self._F.T + Q
        return mean, cov

    def project(self, mean: np.ndarray, cov: np.ndarray):
        w, h = mean[2], mean[3]
        std = np.array([self.std_pos * w, self.std_pos * h, self.std_pos * w, self.std_pos * h])
        R = np.diag(np.square(std))
        return self._H @ mean, self._H @ cov @ self._H.T + R

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray):
        proj_mean, proj_cov = self.project(mean, cov)
        K = np.linalg.solve(proj_cov.T, (cov @ self._H.T).T).T
        innovation = np.asarray(z, dtype=float) - proj_mean
        mean = mean + K @ innovation
        cov = cov - K @ proj_cov @ K.T
        return mean, cov
