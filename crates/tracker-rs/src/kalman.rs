//! Scale-proportional 8-state [xc, yc, w, h, vx, vy, vw, vh] NSA Kalman filter.

pub const MIN_BOX_SIZE: f64 = 1.0;
pub const MIN_NSA_CONF: f64 = 1e-3;
pub const SOLVE_REG_EPS: f64 = 1e-6;
pub const LU_PIVOT_EPS: f64 = 1e-12;

#[derive(Debug, Clone)]
pub struct KalmanConfig {
    pub use_nsa_kalman: bool,
    pub nsa_alpha_min: f64,
    pub nsa_alpha_max: f64,
    pub coasting_velocity_damping: f64,
    pub sigma_p: f64,
    pub sigma_s: f64,
    pub sigma_qp: f64,
    pub sigma_qs: f64,
    pub sigma_qv: f64,
    pub sigma_qvs: f64,
}

impl Default for KalmanConfig {
    fn default() -> Self {
        Self {
            use_nsa_kalman: true,
            nsa_alpha_min: 0.15,
            nsa_alpha_max: 4.0,
            coasting_velocity_damping: 0.5,
            sigma_p: 0.05,
            sigma_s: 0.05,
            sigma_qp: 0.05,
            sigma_qs: 0.05,
            sigma_qv: 0.00625,
            sigma_qvs: 0.00625,
        }
    }
}

#[inline]
pub fn clamp_state_dimensions(mut state: [f64; 8]) -> [f64; 8] {
    for &(size_idx, vel_idx) in &[(2_usize, 6_usize), (3_usize, 7_usize)] {
        if state[size_idx] <= MIN_BOX_SIZE {
            state[size_idx] = MIN_BOX_SIZE;
            state[vel_idx] = if state[vel_idx] <= 0.0 {
                0.0
            } else {
                state[vel_idx]
            };
        }
    }
    state
}

#[inline]
pub fn symmetrize(cov: [[f64; 8]; 8]) -> [[f64; 8]; 8] {
    let mut out = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        out[i][i] = cov[i][i];
        for j in (i + 1)..8 {
            let v = 0.5 * (cov[i][j] + cov[j][i]);
            out[i][j] = v;
            out[j][i] = v;
        }
    }
    out
}

fn lu_solve_4x4(mut a: [[f64; 4]; 4], mut rhs: [[f64; 8]; 4]) -> Option<[[f64; 8]; 4]> {
    for col in 0..4 {
        let mut pivot_row = col;
        let mut max_abs = a[col][col].abs();
        for (row, r_slice) in a.iter().enumerate().skip(col + 1) {
            let val = r_slice[col].abs();
            if val > max_abs {
                max_abs = val;
                pivot_row = row;
            }
        }
        if !max_abs.is_finite() || max_abs < LU_PIVOT_EPS {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            rhs.swap(col, pivot_row);
        }
        let inv_pivot = 1.0 / a[col][col];
        for row in (col + 1)..4 {
            let factor = a[row][col] * inv_pivot;
            if factor == 0.0 {
                continue;
            }
            a[row][col] = 0.0;
            for k in (col + 1)..4 {
                a[row][k] -= factor * a[col][k];
            }
            for k in 0..8 {
                rhs[row][k] -= factor * rhs[col][k];
            }
        }
    }

    let mut sol = [[0.0_f64; 8]; 4];
    for row in (0..4).rev() {
        let diag = a[row][row];
        if !diag.is_finite() || diag.abs() < LU_PIVOT_EPS {
            return None;
        }
        let inv_diag = 1.0 / diag;
        for c in 0..8 {
            let mut sum = rhs[row][c];
            for k in (row + 1)..4 {
                sum -= a[row][k] * sol[k][c];
            }
            sol[row][c] = sum * inv_diag;
        }
    }
    Some(sol)
}

fn jacobi_svd_pinv_solve_4x4(a: [[f64; 4]; 4], rhs: [[f64; 8]; 4]) -> [[f64; 8]; 4] {
    let mut u_cols = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            u_cols[c][r] = a[r][c];
        }
    }
    let mut v_cols = [[0.0_f64; 4]; 4];
    for (i, row) in v_cols.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _sweep in 0..30 {
        let mut converged = true;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let mut alpha = 0.0_f64;
                let mut beta = 0.0_f64;
                let mut gamma = 0.0_f64;
                for r in 0..4 {
                    alpha += u_cols[p][r] * u_cols[p][r];
                    beta += u_cols[q][r] * u_cols[q][r];
                    gamma += u_cols[p][r] * u_cols[q][r];
                }
                let denom = (alpha * beta).sqrt();
                if denom == 0.0 || gamma.abs() <= 1e-15 * denom {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = 1.0_f64.copysign(zeta) / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for r in 0..4 {
                    let up = u_cols[p][r];
                    let uq = u_cols[q][r];
                    u_cols[p][r] = c * up - s * uq;
                    u_cols[q][r] = s * up + c * uq;

                    let vp = v_cols[p][r];
                    let vq = v_cols[q][r];
                    v_cols[p][r] = c * vp - s * vq;
                    v_cols[q][r] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut sigma = [0.0_f64; 4];
    let mut sigma_max = 0.0_f64;
    for j in 0..4 {
        let norm2: f64 = u_cols[j].iter().map(|v| v * v).sum();
        let s_val = norm2.sqrt();
        sigma[j] = s_val;
        if s_val > sigma_max {
            sigma_max = s_val;
        }
        if s_val > 0.0 {
            let inv = 1.0 / s_val;
            for entry in &mut u_cols[j] {
                *entry *= inv;
            }
        }
    }

    let cutoff = 1e-15 * 4.0 * sigma_max;
    let mut pinv = [[0.0_f64; 4]; 4];
    for k in 0..4 {
        if sigma[k] > cutoff {
            let inv_s = 1.0 / sigma[k];
            for i in 0..4 {
                for j in 0..4 {
                    pinv[i][j] += v_cols[k][i] * inv_s * u_cols[k][j];
                }
            }
        }
    }

    let mut out = [[0.0_f64; 8]; 4];
    for i in 0..4 {
        for c in 0..8 {
            let mut sum = 0.0_f64;
            for k in 0..4 {
                sum += pinv[i][k] * rhs[k][c];
            }
            out[i][c] = sum;
        }
    }
    out
}

fn solve_kalman_gain(s_mat: [[f64; 4]; 4], rhs: [[f64; 8]; 4]) -> [[f64; 4]; 8] {
    let mut s_t = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            s_t[i][j] = s_mat[j][i];
        }
    }
    let sol_t = if let Some(sol) = lu_solve_4x4(s_t, rhs) {
        sol
    } else {
        let mut s_reg_t = s_t;
        for i in 0..4 {
            s_reg_t[i][i] += SOLVE_REG_EPS;
        }
        if let Some(sol) = lu_solve_4x4(s_reg_t, rhs) {
            sol
        } else {
            jacobi_svd_pinv_solve_4x4(s_t, rhs)
        }
    };

    let mut k_mat = [[0.0_f64; 4]; 8];
    for i in 0..8 {
        for j in 0..4 {
            k_mat[i][j] = sol_t[j][i];
        }
    }
    k_mat
}

#[derive(Debug, Clone)]
pub struct KalmanEngine {
    pub config: KalmanConfig,
}

impl KalmanEngine {
    pub fn new(config: KalmanConfig) -> Self {
        Self { config }
    }

    fn state_cov_diag_vec(&self, w: f64, h: f64, pos_scale: f64, vel_scale: f64) -> [f64; 8] {
        let ws = w.max(MIN_BOX_SIZE);
        let hs = h.max(MIN_BOX_SIZE);
        let c = &self.config;
        let s = [
            pos_scale * c.sigma_qp * ws,
            pos_scale * c.sigma_qp * hs,
            pos_scale * c.sigma_qs * ws,
            pos_scale * c.sigma_qs * hs,
            vel_scale * c.sigma_qv * ws,
            vel_scale * c.sigma_qv * hs,
            vel_scale * c.sigma_qvs * ws,
            vel_scale * c.sigma_qvs * hs,
        ];
        [
            s[0] * s[0],
            s[1] * s[1],
            s[2] * s[2],
            s[3] * s[3],
            s[4] * s[4],
            s[5] * s[5],
            s[6] * s[6],
            s[7] * s[7],
        ]
    }

    pub fn initiate(&self, z: [f64; 4]) -> ([f64; 8], [[f64; 8]; 8]) {
        let w = z[2].max(MIN_BOX_SIZE);
        let h = z[3].max(MIN_BOX_SIZE);
        let mean = [z[0], z[1], w, h, 0.0, 0.0, 0.0, 0.0];
        let q = self.state_cov_diag_vec(w, h, 2.0, 10.0);
        let mut cov = [[0.0_f64; 8]; 8];
        for i in 0..8 {
            cov[i][i] = q[i];
        }
        (mean, cov)
    }

    pub fn predict(
        &self,
        mean: &[f64; 8],
        cov: &[[f64; 8]; 8],
        is_lost: bool,
    ) -> ([f64; 8], [[f64; 8]; 8]) {
        let q = self.state_cov_diag_vec(mean[2], mean[3], 1.0, 1.0);
        let mut x_in = *mean;
        if is_lost {
            let damp = self.config.coasting_velocity_damping;
            x_in[6] *= damp;
            x_in[7] *= damp;
        }
        let x_pred = clamp_state_dimensions([
            x_in[0] + x_in[4],
            x_in[1] + x_in[5],
            x_in[2] + x_in[6],
            x_in[3] + x_in[7],
            x_in[4],
            x_in[5],
            x_in[6],
            x_in[7],
        ]);

        let mut p_raw = [[0.0_f64; 8]; 8];
        for r in 0..4 {
            for c in 0..4 {
                p_raw[r][c] = cov[r][c] + cov[r][c + 4] + cov[r + 4][c] + cov[r + 4][c + 4];
                p_raw[r][c + 4] = cov[r][c + 4] + cov[r + 4][c + 4];
                p_raw[r + 4][c] = cov[r + 4][c] + cov[r + 4][c + 4];
                p_raw[r + 4][c + 4] = cov[r + 4][c + 4];
            }
        }
        for i in 0..8 {
            p_raw[i][i] += q[i];
        }
        (x_pred, symmetrize(p_raw))
    }

    pub fn update(
        &self,
        mean: &[f64; 8],
        cov: &[[f64; 8]; 8],
        z: [f64; 4],
        conf: f64,
    ) -> ([f64; 8], [[f64; 8]; 8]) {
        let conf_val = if conf.is_finite() { conf } else { 1.0 };
        let wp = mean[2].max(MIN_BOX_SIZE);
        let hp = mean[3].max(MIN_BOX_SIZE);
        let c = &self.config;
        let r0 = [
            (c.sigma_p * wp).powi(2),
            (c.sigma_p * hp).powi(2),
            (c.sigma_s * wp).powi(2),
            (c.sigma_s * hp).powi(2),
        ];
        let r_eff = if c.use_nsa_kalman {
            let cs = conf_val.clamp(MIN_NSA_CONF, 1.0);
            let alpha = ((1.0 - cs) / cs).clamp(c.nsa_alpha_min, c.nsa_alpha_max);
            [alpha * r0[0], alpha * r0[1], alpha * r0[2], alpha * r0[3]]
        } else {
            r0
        };

        let mut s_mat = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                s_mat[i][j] = cov[i][j];
            }
            s_mat[i][i] += r_eff[i];
        }
        let mut rhs = [[0.0_f64; 8]; 4];
        for row in 0..4 {
            for col in 0..8 {
                rhs[row][col] = cov[col][row];
            }
        }
        let k_mat = solve_kalman_gain(s_mat, rhs);

        let innov = [z[0] - mean[0], z[1] - mean[1], z[2] - mean[2], z[3] - mean[3]];
        let mut x_raw = *mean;
        for i in 0..8 {
            x_raw[i] += k_mat[i][0] * innov[0]
                + k_mat[i][1] * innov[1]
                + k_mat[i][2] * innov[2]
                + k_mat[i][3] * innov[3];
        }
        let x_post = clamp_state_dimensions(x_raw);

        let mut t_mat = [[0.0_f64; 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                let mut k_h_p = 0.0;
                for m in 0..4 {
                    k_h_p += k_mat[i][m] * cov[m][j];
                }
                t_mat[i][j] = cov[i][j] - k_h_p;
            }
        }

        let mut p_raw = [[0.0_f64; 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                let mut t_ht_kt = 0.0;
                let mut k_r_kt = 0.0;
                for m in 0..4 {
                    t_ht_kt += t_mat[i][m] * k_mat[j][m];
                    k_r_kt += k_mat[i][m] * r_eff[m] * k_mat[j][m];
                }
                p_raw[i][j] = t_mat[i][j] - t_ht_kt + k_r_kt;
            }
        }
        (x_post, symmetrize(p_raw))
    }
}

#[inline]
pub fn mean_to_xyxy(mean: &[f64; 8], frame_wh: Option<(usize, usize)>) -> (f64, f64, f64, f64) {
    let xc = mean[0];
    let yc = mean[1];
    let w = mean[2].max(MIN_BOX_SIZE);
    let h = mean[3].max(MIN_BOX_SIZE);
    let mut x1 = xc - 0.5 * w;
    let mut y1 = yc - 0.5 * h;
    let mut x2 = xc + 0.5 * w;
    let mut y2 = yc + 0.5 * h;
    if let Some((fw_u, fh_u)) = frame_wh {
        let fw = fw_u as f64;
        let fh = fh_u as f64;
        x1 = x1.clamp(0.0, fw - MIN_BOX_SIZE);
        y1 = y1.clamp(0.0, fh - MIN_BOX_SIZE);
        x2 = x2.min(fw).max(x1 + MIN_BOX_SIZE);
        y2 = y2.min(fh).max(y1 + MIN_BOX_SIZE);
    } else if x2 <= x1 || y2 <= y1 {
        x2 = x1 + MIN_BOX_SIZE;
        y2 = y1 + MIN_BOX_SIZE;
    }
    (x1, y1, x2, y2)
}
