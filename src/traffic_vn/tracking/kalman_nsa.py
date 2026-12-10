"""Scale-proportional 8-state [xc, yc, w, h, vx, vy, vw, vh] NSA Kalman filter."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_MIN_BOX_SIZE: float = 1.0
_MIN_NSA_CONF: float = 1e-3
_SOLVE_REG_EPS: float = 1e-6

_I4: np.ndarray = np.eye(4, dtype=np.float64)
_I8: np.ndarray = np.eye(8, dtype=np.float64)
_F: np.ndarray = np.block([[_I4, _I4], [np.zeros((4, 4), dtype=np.float64), _I4]])
_H: np.ndarray = np.hstack((_I4, np.zeros((4, 4), dtype=np.float64)))


def _clamp_state_dimensions(state: np.ndarray) -> np.ndarray:
    """Enforce w, h >= 1.0 and arrest negative size velocity at the boundary."""
    out = state.astype(np.float64, copy=True)
    for size_idx, vel_idx in ((2, 6), (3, 7)):
        if out[size_idx] <= _MIN_BOX_SIZE:
            out[size_idx] = _MIN_BOX_SIZE
            out[vel_idx] = max(0.0, float(out[vel_idx]))
    return out


def _symmetrize(cov: np.ndarray) -> np.ndarray:
    return np.asarray(0.5 * (cov + cov.T), dtype=np.float64)


def _solve_kalman_gain(s_mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    s_t = s_mat.T
    try:
        return np.asarray(np.linalg.solve(s_t, rhs).T, dtype=np.float64)
    except np.linalg.LinAlgError:
        s_reg_t = (s_mat + _SOLVE_REG_EPS * _I4).T
        try:
            return np.asarray(np.linalg.solve(s_reg_t, rhs).T, dtype=np.float64)
        except np.linalg.LinAlgError:
            return np.asarray((np.linalg.pinv(s_t) @ rhs).T, dtype=np.float64)


@dataclass(slots=True)
class KalmanConfig:
    """Configuration for the scale-proportional 8-state NSA Kalman filter."""

    use_nsa_kalman: bool = True
    nsa_alpha_min: float = 0.15
    nsa_alpha_max: float = 4.0
    coasting_velocity_damping: float = 0.5
    sigma_p: float = 0.05
    sigma_s: float = 0.05
    sigma_qp: float = 0.05
    sigma_qs: float = 0.05
    sigma_qv: float = 0.00625
    sigma_qvs: float = 0.00625

    def __post_init__(self) -> None:
        if self.nsa_alpha_min <= 0.0 or self.nsa_alpha_max < self.nsa_alpha_min:
            raise ValueError("Requires 0 < nsa_alpha_min <= nsa_alpha_max")
        if not (0.0 < self.coasting_velocity_damping <= 1.0):
            raise ValueError("coasting_velocity_damping must be in (0.0, 1.0]")


class ScaleProportionalKalman:
    """8-state [xc, yc, w, h, vx, vy, vw, vh] Kalman filter with NSA noise scaling."""

    def __init__(self, config: KalmanConfig | None = None) -> None:
        self._config = config if config is not None else KalmanConfig()

    @property
    def config(self) -> KalmanConfig:
        return self._config

    def _state_cov_diag(
        self,
        w: float,
        h: float,
        *,
        pos_scale: float,
        vel_scale: float,
    ) -> np.ndarray:
        w_safe = max(w, _MIN_BOX_SIZE)
        h_safe = max(h, _MIN_BOX_SIZE)
        cfg = self._config
        std = np.array(
            [
                pos_scale * cfg.sigma_qp * w_safe,
                pos_scale * cfg.sigma_qp * h_safe,
                pos_scale * cfg.sigma_qs * w_safe,
                pos_scale * cfg.sigma_qs * h_safe,
                vel_scale * cfg.sigma_qv * w_safe,
                vel_scale * cfg.sigma_qv * h_safe,
                vel_scale * cfg.sigma_qvs * w_safe,
                vel_scale * cfg.sigma_qvs * h_safe,
            ],
            dtype=np.float64,
        )
        return np.diag(std * std)

    def initiate(self, z_xc_yc_w_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z_arr = np.asarray(z_xc_yc_w_h, dtype=np.float64)
        w = max(float(z_arr[2]), _MIN_BOX_SIZE)
        h = max(float(z_arr[3]), _MIN_BOX_SIZE)
        mean = np.array(
            [float(z_arr[0]), float(z_arr[1]), w, h, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        cov = self._state_cov_diag(w, h, pos_scale=2.0, vel_scale=10.0)
        return mean, cov

    def predict(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        *,
        is_lost: bool = False,
        coasting_velocity_damping: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        mean_arr = np.asarray(mean, dtype=np.float64)
        cov_arr = np.asarray(cov, dtype=np.float64)
        damping = (
            self._config.coasting_velocity_damping
            if coasting_velocity_damping is None
            else float(coasting_velocity_damping)
        )
        q_mat = self._state_cov_diag(
            float(mean_arr[2]),
            float(mean_arr[3]),
            pos_scale=1.0,
            vel_scale=1.0,
        )
        x_in = mean_arr.astype(np.float64, copy=True)
        if is_lost:
            x_in[6] *= damping
            x_in[7] *= damping
        x_pred = _clamp_state_dimensions(_F @ x_in)
        p_pred = _symmetrize(_F @ cov_arr @ _F.T + q_mat)
        return x_pred, p_pred

    def update(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        z_xc_yc_w_h: np.ndarray,
        *,
        conf: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        mean_arr = np.asarray(mean, dtype=np.float64)
        cov_arr = np.asarray(cov, dtype=np.float64)
        z_arr = np.asarray(z_xc_yc_w_h, dtype=np.float64)
        conf_val = float(conf) if math.isfinite(conf) else 1.0

        w_prior = max(float(mean_arr[2]), _MIN_BOX_SIZE)
        h_prior = max(float(mean_arr[3]), _MIN_BOX_SIZE)
        cfg = self._config
        r_std = np.array(
            [
                cfg.sigma_p * w_prior,
                cfg.sigma_p * h_prior,
                cfg.sigma_s * w_prior,
                cfg.sigma_s * h_prior,
            ],
            dtype=np.float64,
        )
        r_diag = r_std * r_std

        if cfg.use_nsa_kalman:
            c = min(1.0, max(_MIN_NSA_CONF, conf_val))
            alpha = min(cfg.nsa_alpha_max, max(cfg.nsa_alpha_min, (1.0 - c) / c))
            r_mat = np.diag(alpha * r_diag)
        else:
            r_mat = np.diag(r_diag)

        s_mat = _H @ cov_arr @ _H.T + r_mat
        k_mat = _solve_kalman_gain(s_mat, _H @ cov_arr.T)
        x_post = _clamp_state_dimensions(mean_arr + k_mat @ (z_arr - (_H @ mean_arr)))
        i_kh = _I8 - (k_mat @ _H)
        p_post = _symmetrize(i_kh @ cov_arr @ i_kh.T + k_mat @ r_mat @ k_mat.T)
        return x_post, p_post

    @staticmethod
    def mean_to_xyxy(
        mean: np.ndarray,
        frame_wh: tuple[int, int] | None = None,
    ) -> tuple[float, float, float, float]:
        """Convert 8D state mean to clamped valid (x1, y1, x2, y2) tuple."""
        xc = float(mean[0])
        yc = float(mean[1])
        w = max(_MIN_BOX_SIZE, float(mean[2]))
        h = max(_MIN_BOX_SIZE, float(mean[3]))
        x1 = xc - 0.5 * w
        y1 = yc - 0.5 * h
        x2 = xc + 0.5 * w
        y2 = yc + 0.5 * h
        if frame_wh is not None:
            fw, fh = float(frame_wh[0]), float(frame_wh[1])
            x1 = max(0.0, min(fw - _MIN_BOX_SIZE, x1))
            y1 = max(0.0, min(fh - _MIN_BOX_SIZE, y1))
            x2 = max(x1 + _MIN_BOX_SIZE, min(fw, x2))
            y2 = max(y1 + _MIN_BOX_SIZE, min(fh, y2))
        elif x2 <= x1 or y2 <= y1:
            x2 = x1 + _MIN_BOX_SIZE
            y2 = y1 + _MIN_BOX_SIZE
        return (x1, y1, x2, y2)
