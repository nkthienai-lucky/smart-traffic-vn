//! Exact Rust mirror of PerspectiveCBIoUTracker with cross-class hysteresis & OC-SORT velocity.

use crate::cbiou::{box_iou_and_iomin, linear_match};
use crate::kalman::{mean_to_xyxy, KalmanConfig, KalmanEngine};

pub const NUM_CLASSES: usize = 6;
pub const CLASS_COMPAT_GROUP: [usize; NUM_CLASSES] = [0, 1, 1, 1, 0, 2];

pub type DetTuple = (f64, f64, f64, f64, f64, usize);
pub type TrackStateTuple = (usize, (f64, f64, f64, f64), f64, usize, usize, usize);

#[derive(Debug, Clone)]
pub struct PerspectiveConfig {
    pub high_conf: f64,
    pub conf_low: f64,
    pub activation_thres: f64,
    pub min_consecutive_frames: usize,
    pub instant_confirm_conf: f64,
    pub fast_confirm_conf: f64,
    pub tentative_max_miss: usize,
    pub stage3_max_tsu: usize,
    pub ocm_weight: f64,
    pub lost_vel_damping: f64,
    pub enable_oru: bool,
    pub lost_track_buffer_frames: usize,
    pub beta_1: f64,
    pub b_base: f64,
    pub min_biou_s1: f64,
    pub min_biou_s2: f64,
    pub min_biou_s3: f64,
    pub cross_class_matching: bool,
    pub cross_class_min_biou: f64,
    pub size_ratio_max: Option<f64>,
    pub spawn_overlap_iou_max: f64,
    pub dup_track_iou_thres: f64,
    pub dup_track_nested_iou: f64,
    pub dup_track_nested_iomin: f64,
    pub perspective_enabled: bool,
    pub y_horizon: f64,
    pub y_near: f64,
    pub direction_gate_enabled: bool,
    pub min_direction_speed_px: f64,
    pub cos_thres: f64,
    pub kalman: KalmanConfig,
}

#[derive(Debug, Clone)]
struct Tracklet {
    track_id: usize,
    class_id: usize,
    mean: [f64; 8],
    cov: [[f64; 8]; 8],
    last_obs_xy: (f64, f64),
    last_obs_xywh: [f64; 4],
    last_obs_frame: usize,
    last_obs_mean: [f64; 8],
    last_obs_cov: [[f64; 8]; 8],
    obs_history: Vec<(usize, f64, f64)>,
    obs_vel_xy: (f64, f64),
    conf: f64,
    hits: usize,
    age_frames: usize,
    time_since_update: usize,
    confirmed: bool,
    class_votes: [f64; NUM_CLASSES],
}

#[derive(Debug, Clone)]
struct DetItem {
    xyxy: [f64; 4],
    conf: f64,
    class_id: usize,
}

#[inline]
fn compute_perspective_scale(y_foot: f64, frame_h: usize, y_horizon: f64, y_near: f64) -> f64 {
    if frame_h == 0 || y_near <= y_horizon {
        return 0.75;
    }
    let y_norm = (y_foot / frame_h as f64).clamp(0.0, 1.0);
    let raw = (y_norm - y_horizon) / (y_near - y_horizon);
    raw.clamp(0.25, 1.25)
}

#[inline]
fn xyxy_to_meas(xyxy: [f64; 4]) -> [f64; 4] {
    let w = (xyxy[2] - xyxy[0]).max(1.0);
    let h = (xyxy[3] - xyxy[1]).max(1.0);
    [xyxy[0] + 0.5 * w, xyxy[1] + 0.5 * h, w, h]
}

pub struct RustPerspectiveTracker {
    cfg: PerspectiveConfig,
    kf: KalmanEngine,
    next_id: usize,
    tracks_by_cls: [Vec<Tracklet>; NUM_CLASSES],
}

impl RustPerspectiveTracker {
    pub fn new(cfg: PerspectiveConfig) -> Self {
        let kf = KalmanEngine::new(cfg.kalman.clone());
        Self {
            cfg,
            kf,
            next_id: 1,
            tracks_by_cls: std::array::from_fn(|_| Vec::new()),
        }
    }

    pub fn reset(&mut self) {
        self.next_id = 1;
        for vec in &mut self.tracks_by_cls {
            vec.clear();
        }
    }

    fn perspective_betas(&self, boxes: &[[f64; 4]], frame_wh: Option<(usize, usize)>) -> Vec<f64> {
        let n = boxes.len();
        let b_base = self.cfg.b_base;
        if !self.cfg.perspective_enabled || n == 0 {
            return vec![b_base; n];
        }
        let Some((_, fh)) = frame_wh else {
            return vec![b_base; n];
        };
        if fh == 0 {
            return vec![b_base; n];
        }
        boxes
            .iter()
            .map(|b| {
                let s = compute_perspective_scale(b[3], fh, self.cfg.y_horizon, self.cfg.y_near);
                b_base * (0.8 + 0.4 * s)
            })
            .collect()
    }

    fn direction_cost_and_mask(
        &self,
        tracks: &[&Tracklet],
        dets: &[&DetItem],
    ) -> (Option<Vec<f64>>, Option<Vec<bool>>) {
        if tracks.is_empty() || dets.is_empty() {
            return (None, None);
        }
        let need_ocm = self.cfg.ocm_weight > 0.0;
        let need_gate = self.cfg.direction_gate_enabled;
        if !need_ocm && !need_gate {
            return (None, None);
        }
        let m = dets.len();
        let n = tracks.len();
        let mut extra_cost = if need_ocm { Some(vec![0.0_f64; n * m]) } else { None };
        let mut mask = if need_gate { Some(vec![false; n * m]) } else { None };
        let hard_cos_limit = self.cfg.cos_thres.min(-0.75);

        for (ti, trk) in tracks.iter().enumerate() {
            if trk.hits < self.cfg.min_consecutive_frames {
                continue;
            }
            let (ovx, ovy) = trk.obs_vel_xy;
            let obs_spd = ovx.hypot(ovy);
            let (vx, vy, speed) = if obs_spd >= self.cfg.min_direction_speed_px {
                (ovx, ovy, obs_spd)
            } else {
                let kvx = trk.mean[4];
                let kvy = trk.mean[5];
                let kspd = kvx.hypot(kvy);
                if kspd < self.cfg.min_direction_speed_px {
                    continue;
                }
                (kvx, kvy, kspd)
            };
            let w_trk = trk.mean[2].max(1.0);
            let (px, py) = trk.last_obs_xy;
            for (di, det) in dets.iter().enumerate() {
                let det_cx = 0.5 * (det.xyxy[0] + det.xyxy[2]);
                let det_cy = 0.5 * (det.xyxy[1] + det.xyxy[3]);
                let dx = det_cx - px;
                let dy = det_cy - py;
                let disp = dx.hypot(dy);
                if disp <= 0.25 * w_trk {
                    continue;
                }
                let cos_sim = (vx * dx + vy * dy) / (speed * disp);
                if let Some(ec) = extra_cost.as_mut() {
                    if disp > 0.35 * w_trk && cos_sim < 0.0 {
                        ec[ti * m + di] = self.cfg.ocm_weight * (-cos_sim);
                    }
                }
                if let Some(mk) = mask.as_mut() {
                    if disp > 0.60 * w_trk && speed >= 4.0 && cos_sim < hard_cos_limit {
                        mk[ti * m + di] = true;
                    }
                }
            }
        }
        (extra_cost, mask)
    }

    #[inline]
    fn should_confirm(&self, hits: usize, conf: f64) -> bool {
        if hits >= self.cfg.min_consecutive_frames {
            return true;
        }
        if conf >= self.cfg.instant_confirm_conf && hits >= 1 {
            return true;
        }
        conf >= self.cfg.fast_confirm_conf && hits >= 2
    }

    fn apply_match_update(
        &self,
        trk: &mut Tracklet,
        det: &DetItem,
        frame_idx: usize,
        count_hit: bool,
    ) {
        let meas = xyxy_to_meas(det.xyxy);
        let gap = frame_idx.saturating_sub(trk.last_obs_frame);
        let (mean_new, cov_new) = if self.cfg.enable_oru && gap >= 2 {
            let mut m_oru = trk.last_obs_mean;
            let mut c_oru = trk.last_obs_cov;
            let [x0, y0, w0, h0] = trk.last_obs_xywh;
            let dx = meas[0] - x0;
            let dy = meas[1] - y0;
            let dw = meas[2] - w0;
            let dh = meas[3] - h0;
            let inv_gap = 1.0 / (gap as f64);
            for step_k in 1..gap {
                let frac = (step_k as f64) * inv_gap;
                let (mp, cp) = self.kf.predict(&m_oru, &c_oru, false);
                let z_virt = [x0 + frac * dx, y0 + frac * dy, w0 + frac * dw, h0 + frac * dh];
                let (mu, cu) = self.kf.update(&mp, &cp, z_virt, det.conf);
                m_oru = mu;
                c_oru = cu;
            }
            let (mp, cp) = self.kf.predict(&m_oru, &c_oru, false);
            self.kf.update(&mp, &cp, meas, det.conf)
        } else {
            self.kf.update(&trk.mean, &trk.cov, meas, det.conf)
        };
        trk.mean = mean_new;
        trk.cov = cov_new;
        let nx = meas[0];
        let ny = meas[1];
        trk.obs_history.push((frame_idx, nx, ny));
        if trk.obs_history.len() > 3 {
            trk.obs_history.remove(0);
        }
        let (ref_f, ox, oy) = trk.obs_history[0];
        let dt = frame_idx.saturating_sub(ref_f).max(1) as f64;
        trk.obs_vel_xy = ((nx - ox) / dt, (ny - oy) / dt);
        trk.last_obs_xy = (nx, ny);
        trk.last_obs_xywh = meas;
        trk.last_obs_frame = frame_idx;
        trk.last_obs_mean = mean_new;
        trk.last_obs_cov = cov_new;
        trk.conf = det.conf;
        if count_hit {
            trk.hits += 1;
        }
        trk.time_since_update = 0;

        for k in 0..NUM_CLASSES {
            trk.class_votes[k] *= 0.90;
        }
        trk.class_votes[det.class_id] += det.conf;
        let mut best_cid = trk.class_id;
        let mut best_score = trk.class_votes[best_cid];
        for (k, &v) in trk.class_votes.iter().enumerate() {
            if v > best_score + 1e-12 {
                best_score = v;
                best_cid = k;
            }
        }
        trk.class_id = best_cid;
        if count_hit && self.should_confirm(trk.hits, det.conf) {
            trk.confirmed = true;
        }
    }

    fn emit_active(&self, frame_wh: Option<(usize, usize)>) -> Vec<TrackStateTuple> {
        let mut out = Vec::new();
        for cid in 0..NUM_CLASSES {
            for trk in &self.tracks_by_cls[cid] {
                if !trk.confirmed || trk.time_since_update > 0 {
                    continue;
                }
                let xyxy = mean_to_xyxy(&trk.mean, frame_wh);
                out.push((
                    trk.track_id,
                    xyxy,
                    trk.conf,
                    trk.class_id,
                    trk.age_frames,
                    trk.time_since_update,
                ));
            }
        }
        out
    }

    pub fn predict_only(
        &mut self,
        frame_wh: Option<(usize, usize)>,
        is_stride_skip: bool,
    ) -> Vec<TrackStateTuple> {
        let mut out = Vec::new();
        for cid in 0..NUM_CLASSES {
            let old = std::mem::take(&mut self.tracks_by_cls[cid]);
            let mut kept = Vec::with_capacity(old.len());
            for mut trk in old {
                let is_lost = !is_stride_skip;
                if is_lost && trk.time_since_update >= 3 {
                    trk.mean[4] *= self.cfg.lost_vel_damping;
                    trk.mean[5] *= self.cfg.lost_vel_damping;
                }
                let (m_p, c_p) = self.kf.predict(&trk.mean, &trk.cov, is_lost);
                trk.mean = m_p;
                trk.cov = c_p;
                trk.age_frames += 1;
                if is_lost {
                    trk.time_since_update += 1;
                }
                if is_stride_skip {
                    if trk.confirmed && trk.time_since_update == 0 {
                        let xyxy = mean_to_xyxy(&trk.mean, frame_wh);
                        out.push((trk.track_id, xyxy, trk.conf, trk.class_id, trk.age_frames, 0));
                    }
                    kept.push(trk);
                } else if trk.confirmed && trk.time_since_update <= self.cfg.lost_track_buffer_frames {
                    let xyxy = mean_to_xyxy(&trk.mean, frame_wh);
                    out.push((
                        trk.track_id,
                        xyxy,
                        trk.conf,
                        trk.class_id,
                        trk.age_frames,
                        trk.time_since_update,
                    ));
                    kept.push(trk);
                } else if !trk.confirmed && trk.time_since_update <= self.cfg.tentative_max_miss {
                    kept.push(trk);
                }
            }
            self.tracks_by_cls[cid] = kept;
        }
        out
    }

    pub fn update(
        &mut self,
        detections: &[DetTuple],
        frame_idx: usize,
        frame_wh: Option<(usize, usize)>,
    ) -> Result<Vec<TrackStateTuple>, String> {
        let mut all_tracks: Vec<Tracklet> = Vec::new();
        for cid in 0..NUM_CLASSES {
            for mut trk in std::mem::take(&mut self.tracks_by_cls[cid]) {
                if trk.time_since_update >= 3 {
                    trk.mean[4] *= self.cfg.lost_vel_damping;
                    trk.mean[5] *= self.cfg.lost_vel_damping;
                }
                let (m_p, c_p) = self.kf.predict(&trk.mean, &trk.cov, trk.time_since_update > 0);
                trk.mean = m_p;
                trk.cov = c_p;
                trk.age_frames += 1;
                trk.time_since_update += 1;
                all_tracks.push(trk);
            }
        }
        let pred_boxes: Vec<[f64; 4]> = all_tracks
            .iter()
            .map(|t| {
                let b = mean_to_xyxy(&t.mean, frame_wh);
                [b.0, b.1, b.2, b.3]
            })
            .collect();

        let mut dets_by_cls: [Vec<DetItem>; NUM_CLASSES] = std::array::from_fn(|_| Vec::new());
        for &(x1, y1, x2, y2, conf, cid) in detections {
            if cid < NUM_CLASSES {
                dets_by_cls[cid].push(DetItem { xyxy: [x1, y1, x2, y2], conf, class_id: cid });
            }
        }

        let mut trk_idx_by_cls: [Vec<usize>; NUM_CLASSES] = std::array::from_fn(|_| Vec::new());
        for (idx, trk) in all_tracks.iter().enumerate() {
            trk_idx_by_cls[trk.class_id].push(idx);
        }

        let mut kept_flag = vec![false; all_tracks.len()];
        let mut unmatched_conf_idx: Vec<usize> = Vec::new();
        let mut unmatched_high_dets: Vec<DetItem> = Vec::new();
        let match_high_floor = self.cfg.high_conf.min(self.cfg.activation_thres);

        for cid in 0..NUM_CLASSES {
            let high_dets: Vec<&DetItem> =
                dets_by_cls[cid].iter().filter(|d| d.conf >= match_high_floor).collect();
            let low_dets: Vec<&DetItem> = dets_by_cls[cid]
                .iter()
                .filter(|d| d.conf >= self.cfg.conf_low && d.conf < match_high_floor)
                .collect();

            let mut conf_act: Vec<usize> = Vec::new();
            let mut lost_trks: Vec<usize> = Vec::new();
            let mut tent_pool: Vec<usize> = Vec::new();
            for &ti in &trk_idx_by_cls[cid] {
                if all_tracks[ti].confirmed {
                    if all_tracks[ti].time_since_update == 1 {
                        conf_act.push(ti);
                    } else {
                        lost_trks.push(ti);
                    }
                } else {
                    tent_pool.push(ti);
                }
            }

            // Stage 1
            let (rem_act_s1, rem_high_s1) = if !conf_act.is_empty() && !high_dets.is_empty() {
                let t_boxes: Vec<[f64; 4]> = conf_act.iter().map(|&i| pred_boxes[i]).collect();
                let d_boxes: Vec<[f64; 4]> = high_dets.iter().map(|d| d.xyxy).collect();
                let ba = vec![self.cfg.beta_1; t_boxes.len()];
                let bb = vec![self.cfg.beta_1; d_boxes.len()];
                let (m1, rem_a, rem_b) = linear_match(
                    &t_boxes,
                    &d_boxes,
                    &ba,
                    &bb,
                    self.cfg.min_biou_s1,
                    self.cfg.size_ratio_max,
                    None,
                    None,
                )?;
                for (ti_loc, di_loc) in m1 {
                    let ti = conf_act[ti_loc];
                    self.apply_match_update(&mut all_tracks[ti], high_dets[di_loc], frame_idx, true);
                    kept_flag[ti] = true;
                }
                (rem_a, rem_b)
            } else {
                ((0..conf_act.len()).collect(), (0..high_dets.len()).collect())
            };

            // Stage 2
            let mut s2_trks: Vec<usize> = rem_act_s1.into_iter().map(|i| conf_act[i]).collect();
            s2_trks.extend(lost_trks);
            let s2_dets: Vec<&DetItem> = rem_high_s1.into_iter().map(|j| high_dets[j]).collect();
            let (rem_s2_t, rem_high_s2) = if !s2_trks.is_empty() && !s2_dets.is_empty() {
                let t_boxes: Vec<[f64; 4]> = s2_trks.iter().map(|&i| pred_boxes[i]).collect();
                let d_boxes: Vec<[f64; 4]> = s2_dets.iter().map(|d| d.xyxy).collect();
                let t_refs: Vec<&Tracklet> = s2_trks.iter().map(|&i| &all_tracks[i]).collect();
                let ba = self.perspective_betas(&t_boxes, frame_wh);
                let bb = self.perspective_betas(&d_boxes, frame_wh);
                let (ocm, mask) = self.direction_cost_and_mask(&t_refs, &s2_dets);
                let (m2, rem_a, rem_b) = linear_match(
                    &t_boxes,
                    &d_boxes,
                    &ba,
                    &bb,
                    self.cfg.min_biou_s2,
                    self.cfg.size_ratio_max,
                    mask.as_deref(),
                    ocm.as_deref(),
                )?;
                for (ti_loc, di_loc) in m2 {
                    let ti = s2_trks[ti_loc];
                    self.apply_match_update(&mut all_tracks[ti], s2_dets[di_loc], frame_idx, true);
                    kept_flag[ti] = true;
                }
                (rem_a, rem_b)
            } else {
                ((0..s2_trks.len()).collect(), (0..s2_dets.len()).collect())
            };

            // Stage 3a (tsu <= 2) + Stage 3a-ext (2 < tsu <= stage3_max_tsu)
            let mut s3_recent: Vec<usize> = Vec::new();
            let mut s3_ext: Vec<usize> = Vec::new();
            let mut still_lost: Vec<usize> = Vec::new();
            for &i_loc in &rem_s2_t {
                let ti = s2_trks[i_loc];
                let tsu = all_tracks[ti].time_since_update;
                if tsu <= 2 {
                    s3_recent.push(ti);
                } else if tsu <= self.cfg.stage3_max_tsu {
                    s3_ext.push(ti);
                } else {
                    still_lost.push(ti);
                }
            }
            let mut rem_low_dets: Vec<&DetItem> = low_dets;
            if !s3_recent.is_empty() && !rem_low_dets.is_empty() {
                let t_boxes: Vec<[f64; 4]> = s3_recent.iter().map(|&i| pred_boxes[i]).collect();
                let d_boxes: Vec<[f64; 4]> = rem_low_dets.iter().map(|d| d.xyxy).collect();
                let t_refs: Vec<&Tracklet> = s3_recent.iter().map(|&i| &all_tracks[i]).collect();
                let ba = self.perspective_betas(&t_boxes, frame_wh);
                let bb = self.perspective_betas(&d_boxes, frame_wh);
                let (ocm, mask) = self.direction_cost_and_mask(&t_refs, &rem_low_dets);
                let (m3, rem_t3, rem_d3) = linear_match(
                    &t_boxes,
                    &d_boxes,
                    &ba,
                    &bb,
                    self.cfg.min_biou_s3,
                    self.cfg.size_ratio_max,
                    mask.as_deref(),
                    ocm.as_deref(),
                )?;
                for (ti_loc, di_loc) in m3 {
                    let ti = s3_recent[ti_loc];
                    self.apply_match_update(&mut all_tracks[ti], rem_low_dets[di_loc], frame_idx, true);
                    kept_flag[ti] = true;
                }
                for i_loc in rem_t3 {
                    unmatched_conf_idx.push(s3_recent[i_loc]);
                }
                rem_low_dets = rem_d3.into_iter().map(|j| rem_low_dets[j]).collect();
            } else {
                unmatched_conf_idx.extend(s3_recent);
            }

            if !s3_ext.is_empty() && !rem_low_dets.is_empty() {
                let t_boxes: Vec<[f64; 4]> = s3_ext.iter().map(|&i| pred_boxes[i]).collect();
                let d_boxes: Vec<[f64; 4]> = rem_low_dets.iter().map(|d| d.xyxy).collect();
                let t_refs: Vec<&Tracklet> = s3_ext.iter().map(|&i| &all_tracks[i]).collect();
                let ba = self.perspective_betas(&t_boxes, frame_wh);
                let bb = self.perspective_betas(&d_boxes, frame_wh);
                let (ocm, mask) = self.direction_cost_and_mask(&t_refs, &rem_low_dets);
                let (m3e, rem_t3e, rem_d3e) = linear_match(
                    &t_boxes,
                    &d_boxes,
                    &ba,
                    &bb,
                    self.cfg.min_biou_s3.max(0.25),
                    self.cfg.size_ratio_max,
                    mask.as_deref(),
                    ocm.as_deref(),
                )?;
                for (ti_loc, di_loc) in m3e {
                    let ti = s3_ext[ti_loc];
                    self.apply_match_update(&mut all_tracks[ti], rem_low_dets[di_loc], frame_idx, true);
                    kept_flag[ti] = true;
                }
                for i_loc in rem_t3e {
                    unmatched_conf_idx.push(s3_ext[i_loc]);
                }
                rem_low_dets = rem_d3e.into_iter().map(|j| rem_low_dets[j]).collect();
            } else {
                unmatched_conf_idx.extend(s3_ext);
            }
            unmatched_conf_idx.extend(still_lost);

            // Stage 4
            let rem_high_dets: Vec<&DetItem> = rem_high_s2.into_iter().map(|j| s2_dets[j]).collect();
            let mut rem_tent_idx: Vec<usize> = if !tent_pool.is_empty() && !rem_high_dets.is_empty() {
                let t_boxes: Vec<[f64; 4]> = tent_pool.iter().map(|&i| pred_boxes[i]).collect();
                let d_boxes: Vec<[f64; 4]> = rem_high_dets.iter().map(|d| d.xyxy).collect();
                let ba = vec![self.cfg.beta_1; t_boxes.len()];
                let bb = vec![self.cfg.beta_1; d_boxes.len()];
                let (m4, rem_tent, rem_det4) = linear_match(
                    &t_boxes,
                    &d_boxes,
                    &ba,
                    &bb,
                    self.cfg.min_biou_s1,
                    self.cfg.size_ratio_max,
                    None,
                    None,
                )?;
                for (ti_loc, di_loc) in m4 {
                    let ti = tent_pool[ti_loc];
                    self.apply_match_update(&mut all_tracks[ti], rem_high_dets[di_loc], frame_idx, true);
                    kept_flag[ti] = true;
                }
                for di_loc in rem_det4 {
                    unmatched_high_dets.push(rem_high_dets[di_loc].clone());
                }
                rem_tent.into_iter().map(|i| tent_pool[i]).collect()
            } else {
                for d in rem_high_dets {
                    unmatched_high_dets.push(d.clone());
                }
                tent_pool
            };

            // Stage 4b: low-conf continuation & tentative coasting
            if !rem_tent_idx.is_empty() && !rem_low_dets.is_empty() {
                let t_boxes: Vec<[f64; 4]> = rem_tent_idx.iter().map(|&i| pred_boxes[i]).collect();
                let d_boxes: Vec<[f64; 4]> = rem_low_dets.iter().map(|d| d.xyxy).collect();
                let ba = vec![self.cfg.beta_1; t_boxes.len()];
                let bb = vec![self.cfg.beta_1; d_boxes.len()];
                let (m4b, rem_t4b, _) = linear_match(
                    &t_boxes,
                    &d_boxes,
                    &ba,
                    &bb,
                    self.cfg.min_biou_s3.max(0.35),
                    self.cfg.size_ratio_max,
                    None,
                    None,
                )?;
                for (ti_loc, di_loc) in m4b {
                    let ti = rem_tent_idx[ti_loc];
                    self.apply_match_update(&mut all_tracks[ti], rem_low_dets[di_loc], frame_idx, false);
                    kept_flag[ti] = true;
                }
                rem_tent_idx = rem_t4b.into_iter().map(|i| rem_tent_idx[i]).collect();
            }
            for ti in rem_tent_idx {
                if all_tracks[ti].time_since_update <= self.cfg.tentative_max_miss {
                    kept_flag[ti] = true;
                }
            }
        }

        // Stage 3b: compatible cross-class recovery
        if self.cfg.cross_class_matching
            && !unmatched_conf_idx.is_empty()
            && !unmatched_high_dets.is_empty()
        {
            let t_boxes: Vec<[f64; 4]> = unmatched_conf_idx.iter().map(|&i| pred_boxes[i]).collect();
            let d_boxes: Vec<[f64; 4]> = unmatched_high_dets.iter().map(|d| d.xyxy).collect();
            let t_refs: Vec<&Tracklet> = unmatched_conf_idx.iter().map(|&i| &all_tracks[i]).collect();
            let d_refs: Vec<&DetItem> = unmatched_high_dets.iter().collect();
            let m_len = d_refs.len();
            let mut compat_disallow = vec![false; t_refs.len() * m_len];
            for (ti_loc, &ti) in unmatched_conf_idx.iter().enumerate() {
                let g_trk = CLASS_COMPAT_GROUP[all_tracks[ti].class_id];
                for (di_loc, det) in d_refs.iter().enumerate() {
                    if CLASS_COMPAT_GROUP[det.class_id] != g_trk {
                        compat_disallow[ti_loc * m_len + di_loc] = true;
                    }
                }
            }
            let (cc_ocm, dir_opt) = self.direction_cost_and_mask(&t_refs, &d_refs);
            if let Some(dir_mask) = dir_opt {
                for (idx, v) in dir_mask.into_iter().enumerate() {
                    if v {
                        compat_disallow[idx] = true;
                    }
                }
            }
            let ba = self.perspective_betas(&t_boxes, frame_wh);
            let bb = self.perspective_betas(&d_boxes, frame_wh);
            let min_biou_cc = self.cfg.min_biou_s2.max(self.cfg.cross_class_min_biou);
            let (m_cc, rem_t_cc, rem_d_cc) = linear_match(
                &t_boxes,
                &d_boxes,
                &ba,
                &bb,
                min_biou_cc,
                self.cfg.size_ratio_max,
                Some(&compat_disallow),
                cc_ocm.as_deref(),
            )?;
            for (ti_loc, di_loc) in m_cc {
                let ti = unmatched_conf_idx[ti_loc];
                self.apply_match_update(&mut all_tracks[ti], &unmatched_high_dets[di_loc], frame_idx, true);
                kept_flag[ti] = true;
            }
            unmatched_conf_idx = rem_t_cc.into_iter().map(|i| unmatched_conf_idx[i]).collect();
            unmatched_high_dets = rem_d_cc.into_iter().map(|j| unmatched_high_dets[j].clone()).collect();
        }

        for ti in unmatched_conf_idx {
            if all_tracks[ti].time_since_update <= self.cfg.lost_track_buffer_frames {
                kept_flag[ti] = true;
            }
        }

        let mut kept_survivors: Vec<Tracklet> = Vec::with_capacity(all_tracks.len());
        for (trk, keep) in all_tracks.into_iter().zip(kept_flag) {
            if keep {
                kept_survivors.push(trk);
            }
        }

        // Deduplicate active confirmed tracks within compatible groups
        let mut active_confirmed: Vec<(usize, [f64; 4], usize)> = kept_survivors
            .iter()
            .enumerate()
            .filter(|(_, t)| t.confirmed && t.time_since_update == 0)
            .map(|(idx, t)| {
                let b = mean_to_xyxy(&t.mean, frame_wh);
                (idx, [b.0, b.1, b.2, b.3], CLASS_COMPAT_GROUP[t.class_id])
            })
            .collect();
        active_confirmed.sort_by(|a, b| {
            let ta = &kept_survivors[a.0];
            let tb = &kept_survivors[b.0];
            tb.hits
                .cmp(&ta.hits)
                .then_with(|| tb.age_frames.cmp(&ta.age_frames))
                .then_with(|| tb.conf.total_cmp(&ta.conf))
        });

        let mut suppressed = vec![false; kept_survivors.len()];
        let mut kept_conf_boxes: Vec<([f64; 4], usize)> = Vec::new();
        for (idx, box_a, grp_a) in active_confirmed {
            let mut dup = false;
            for &(box_k, grp_k) in &kept_conf_boxes {
                if grp_a != grp_k {
                    continue;
                }
                let (iou, iomin) = box_iou_and_iomin(box_a, box_k);
                if iou >= self.cfg.dup_track_iou_thres
                    || (iou >= self.cfg.dup_track_nested_iou
                        && iomin >= self.cfg.dup_track_nested_iomin)
                {
                    dup = true;
                    break;
                }
            }
            if dup {
                suppressed[idx] = true;
            } else {
                kept_conf_boxes.push((box_a, grp_a));
            }
        }
        if suppressed.iter().any(|&s| s) {
            kept_survivors = kept_survivors
                .into_iter()
                .enumerate()
                .filter_map(|(i, t)| if suppressed[i] { None } else { Some(t) })
                .collect();
        }

        // Spawn guard + birth
        for det in unmatched_high_dets {
            if det.conf < self.cfg.activation_thres {
                continue;
            }
            let d_grp = CLASS_COMPAT_GROUP[det.class_id];
            let mut blocked = false;
            for &(gb, gg) in &kept_conf_boxes {
                if gg != d_grp {
                    continue;
                }
                let (iou_s, iomin_s) = box_iou_and_iomin(det.xyxy, gb);
                if iou_s >= self.cfg.spawn_overlap_iou_max || (iou_s >= 0.35 && iomin_s >= 0.80) {
                    blocked = true;
                    break;
                }
            }
            if blocked {
                continue;
            }
            let meas = xyxy_to_meas(det.xyxy);
            let (mean0, cov0) = self.kf.initiate(meas);
            let mut votes = [0.0_f64; NUM_CLASSES];
            votes[det.class_id] = det.conf;
            let tid = self.next_id;
            self.next_id += 1;
            kept_conf_boxes.push((det.xyxy, d_grp));
            kept_survivors.push(Tracklet {
                track_id: tid,
                class_id: det.class_id,
                mean: mean0,
                cov: cov0,
                last_obs_xy: (meas[0], meas[1]),
                last_obs_xywh: meas,
                last_obs_frame: frame_idx,
                last_obs_mean: mean0,
                last_obs_cov: cov0,
                obs_history: vec![(frame_idx, meas[0], meas[1])],
                obs_vel_xy: (0.0, 0.0),
                conf: det.conf,
                hits: 1,
                age_frames: 1,
                time_since_update: 0,
                confirmed: self.should_confirm(1, det.conf),
                class_votes: votes,
            });
        }

        for t in kept_survivors {
            self.tracks_by_cls[t.class_id].push(t);
        }

        Ok(self.emit_active(frame_wh))
    }
}
