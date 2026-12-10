//! Pure-Rust PyO3 Perspective-Aware C-BIoU + NSA Kalman tracker crate.

pub mod cbiou;
pub mod gallery;
pub mod kalman;
pub mod lsap;
pub mod tracker;

use gallery::PyRustVectorGallery;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use kalman::KalmanConfig;
use tracker::{DetTuple, PerspectiveConfig, RustPerspectiveTracker, TrackStateTuple};

#[pyclass(name = "PyRustPerspectiveTracker")]
pub struct PyRustPerspectiveTracker {
    inner: RustPerspectiveTracker,
}

#[pymethods]
impl PyRustPerspectiveTracker {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        *,
        high_conf = 0.45,
        conf_low = 0.16,
        activation_thres = 0.55,
        min_consecutive_frames = 3,
        instant_confirm_conf = 0.90,
        fast_confirm_conf = 0.60,
        tentative_max_miss = 1,
        stage3_max_tsu = 5,
        ocm_weight = 0.18,
        lost_vel_damping = 0.90,
        enable_oru = true,
        lost_track_buffer_frames = 60,
        beta_1 = 0.15,
        b_base = 0.35,
        min_biou_s1 = 0.20,
        min_biou_s2 = 0.15,
        min_biou_s3 = 0.20,
        cross_class_matching = true,
        cross_class_min_biou = 0.25,
        size_ratio_max = Some(2.5),
        spawn_overlap_iou_max = 0.45,
        dup_track_iou_thres = 0.50,
        dup_track_nested_iou = 0.35,
        dup_track_nested_iomin = 0.85,
        perspective_enabled = true,
        y_horizon = 0.15,
        y_near = 0.95,
        direction_gate_enabled = true,
        min_direction_speed_px = 2.0,
        cos_thres = -0.5,
        use_nsa_kalman = true,
        nsa_alpha_min = 0.15,
        nsa_alpha_max = 4.0,
        coasting_velocity_damping = 0.5,
    ))]
    fn new(
        high_conf: f64,
        conf_low: f64,
        activation_thres: f64,
        min_consecutive_frames: usize,
        instant_confirm_conf: f64,
        fast_confirm_conf: f64,
        tentative_max_miss: usize,
        stage3_max_tsu: usize,
        ocm_weight: f64,
        lost_vel_damping: f64,
        enable_oru: bool,
        lost_track_buffer_frames: usize,
        beta_1: f64,
        b_base: f64,
        min_biou_s1: f64,
        min_biou_s2: f64,
        min_biou_s3: f64,
        cross_class_matching: bool,
        cross_class_min_biou: f64,
        size_ratio_max: Option<f64>,
        spawn_overlap_iou_max: f64,
        dup_track_iou_thres: f64,
        dup_track_nested_iou: f64,
        dup_track_nested_iomin: f64,
        perspective_enabled: bool,
        y_horizon: f64,
        y_near: f64,
        direction_gate_enabled: bool,
        min_direction_speed_px: f64,
        cos_thres: f64,
        use_nsa_kalman: bool,
        nsa_alpha_min: f64,
        nsa_alpha_max: f64,
        coasting_velocity_damping: f64,
    ) -> Self {
        let mut kalman = KalmanConfig::default();
        kalman.use_nsa_kalman = use_nsa_kalman;
        kalman.nsa_alpha_min = nsa_alpha_min;
        kalman.nsa_alpha_max = nsa_alpha_max;
        kalman.coasting_velocity_damping = coasting_velocity_damping;

        let cfg = PerspectiveConfig {
            high_conf,
            conf_low,
            activation_thres,
            min_consecutive_frames,
            instant_confirm_conf,
            fast_confirm_conf,
            tentative_max_miss,
            stage3_max_tsu,
            ocm_weight,
            lost_vel_damping,
            enable_oru,
            lost_track_buffer_frames,
            beta_1,
            b_base,
            min_biou_s1,
            min_biou_s2,
            min_biou_s3,
            cross_class_matching,
            cross_class_min_biou,
            size_ratio_max,
            spawn_overlap_iou_max,
            dup_track_iou_thres,
            dup_track_nested_iou,
            dup_track_nested_iomin,
            perspective_enabled,
            y_horizon,
            y_near,
            direction_gate_enabled,
            min_direction_speed_px,
            cos_thres,
            kalman,
        };
        Self {
            inner: RustPerspectiveTracker::new(cfg),
        }
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    #[pyo3(signature = (_frame_idx, _ts_ms, frame_wh = None, is_stride_skip = false))]
    fn predict_only(
        &mut self,
        _frame_idx: usize,
        _ts_ms: i64,
        frame_wh: Option<(usize, usize)>,
        is_stride_skip: bool,
    ) -> Vec<TrackStateTuple> {
        self.inner.predict_only(frame_wh, is_stride_skip)
    }

    #[pyo3(signature = (detections, frame_idx, _ts_ms, frame_wh = None))]
    fn update(
        &mut self,
        detections: Vec<DetTuple>,
        frame_idx: usize,
        _ts_ms: i64,
        frame_wh: Option<(usize, usize)>,
    ) -> PyResult<Vec<TrackStateTuple>> {
        self.inner
            .update(&detections, frame_idx, frame_wh)
            .map_err(PyValueError::new_err)
    }
}

#[pymodule]
fn traffic_vn_tracker_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRustPerspectiveTracker>()?;
    m.add_class::<PyRustVectorGallery>()?;
    Ok(())
}
