# M4 Design Spec — Homography Calibration, Far-Field Speed Estimation, Two-Way Flow Counting & Anti-False-Alarm Violation FSM (`smart-traffic-vn`)

- **Ngày lập:** `2026-12-10` *(Đã cập nhật đầy đủ theo Adversarial Spec Audit: `3 Critical`, `5 Major`, `3 Minor`)*
- **Trạng thái:** `Spec Ready (7-Layer Guardrails & Audited)`
- **Phạm vi Milestone:** `M4` — Hoàn thiện phân hệ phân tích giao thông không gian-thời gian trên mặt đường (`src/traffic_vn/analytics/`), sạch hoàn toàn `AGPL-3.0` (`ultralytics`), không phụ thuộc `torch`, chạy được ở cả CPU CI (`--extra cpu`) lẫn Edge GPU (`RTX 5060`):
  1. Hiệu chuẩn **Homography mặt đường** $H \in \mathbb{R}^{3\times 3}$ (`configs/cameras/<cam_id>.yaml`) + kiểm định hình học tổng quát & dấu xạ ảnh `CV_CALIB_001`.
  2. **Far-Field Uncertainty Guard** bằng giá trị kỳ dị lớn nhất (SVD) của Jacobian quy đổi về pixel chuẩn $\sigma_{\max}(J_{\text{ref}}(u,v))$ và `speed_roi_norm`.
  3. **Sliding-Window Median Speed Estimation** với cặp điểm có bước thời gian `dt >= 0.20s` và ngưỡng vật lý `0..140 km/h` (hard cap `<= 160 km/h`).
  4. **Đếm lưu lượng hai chiều theo vạch (`Line Crossing`)** theo nửa mặt phẳng mở/đóng chuẩn xác (`half-open`) + `cooldown_sec` + giữ neo khi tốc độ chậm.
  5. **Anti-False-Alarm Violation FSM (`IDLE -> SUSPECT -> CONFIRMED -> RESOLVED`)** cho 4 luật: `WRONG_WAY`, `WRONG_LANE`, `ILLEGAL_STOP`, `OVERSPEED`, hỗ trợ TTL chống mất track khi detector miss 1–2 frame và cơ chế `ViolationPlateUpdate` khi LPR chốt biển muộn.

---

## 1. Bối cảnh, Ràng buộc Kiến trúc & Non-Goals (`M4`)

### 1.1. Đầu vào từ `M1–M3`
1. **Tracks (`M2`):** Danh sách `TrackState` mỗi frame (tọa độ `xyxy` theo pixel ảnh gốc, `class_id` chuẩn `0..5`, `track_id`, `ts_ms`, `time_since_update`).
   - *Lưu ý vòng đời Tracker:* `PerspectiveCBIoUTracker.update()` có thể bỏ qua một track khỏi danh sách trả về khi detector trượt 1–2 frame dù vẫn giữ trong `lost_tracks` (`lost_track_buffer_sec = 2.0s`). Vì vậy mọi bộ đệm theo dõi (`speed`, `counting`, `violations`) **chỉ được dọn (`prune`) sau khi track vắng mặt quá `track_stale_sec = 2.0s`**, tuyệt đối không xóa ngay khi thiếu 1 frame.
2. **LPR States (`M3`):** `dict[int, TrackPlateState]` từ `LprCascade.process_frame(...)` để gắn `plate_text` khi có biển số đã khóa (`status == "CONFIRMED"`), đồng thời phát `ViolationPlateUpdate` nếu biển số được LPR khóa sau thời điểm vi phạm đã `CONFIRMED`.
3. **4 Clip VN thực địa:** `vid1908_img0578_val_01` (`1920x1080`), `vid1908_img0577_test_01` (`3840x2160`), `vid2107_105650_val_01` (`3840x2160`), `vid2107_113031_test_01` (`3840x2160`).
   - *Minh bạch khoa học:* Các video quay thực địa không có súng bắn tốc độ / trắc địa laser mặt đường. Mọi YAML mặc định gắn `calibration_mode: approximate_urban_lane_3_5m`, dùng **Synthetic Perspective Camera Ground-Truth** cho kiểm chứng MAE/RMSE định lượng và 4 clip VN thật cho replay kiểm chứng phân bố vật lý.

### 1.2. Ràng buộc Cô lập, Logging & Hiệu năng
- **Zero `ultralytics`, Zero `torch`, Zero `cv2.imshow`:** Mọi module trong `src/traffic_vn/analytics/` chỉ dùng `numpy`, `cv2`, `pydantic`, `pyyaml` và stdlib. Cập nhật `tests/unit/test_import_boundaries.py` để đưa `"analytics/"` vào `_FORBIDDEN_OFFLINE_TRAIN_CONSUMERS` và cấm import `torch` trong `src/traffic_vn/analytics/`.
- **Rate-Limited Warning (`docs/05` §3):** Mọi từ chối tốc độ tại runtime (`behind_horizon`, `far_field_jacobian`) ghi log thông qua `StructuredLogger.warning(..., error_code=ErrorCode.CV_CALIB_001)` với giới hạn tối đa 1 log/10s theo `(cam_id, CV_CALIB_001)`.
- **Non-Goals trong `M4`:** Chưa đóng gói `TensorRT` / `OpenVINO` / `Adaptive Detect Stride` / `Motion Gate` / `MediaMTX` / FastAPI Web UI / SQLite WAL / `Rerun .rrd` (thuộc **`M5`**).

---

## 2. Schemas & Hợp đồng API (`src/traffic_vn/schemas.py` + `configs/cameras/*.yaml`)

Mọi số thực cấu hình/đầu ra đều dùng kiểu hữu hạn (`allow_inf_nan=False`, bổ sung `FinitePositiveFloat` và `FiniteNonNegativeFloat` bên cạnh `FiniteFloat` bởi `PositiveFloat`/`NonNegativeFloat` mặc định của Pydantic không chặn `inf`). Toàn bộ tọa độ ảnh trong YAML dùng `[0.0, 1.0]` (`CornerPair`) gắn cùng `(reference_width, reference_height)`.

### 2.1. Input Configuration Schemas (`_StrictModel`, `extra="forbid"`)
- `Point2D = tuple[FiniteFloat, FiniteFloat]`
- `CalibrationMode = Literal["surveyed_ground_truth", "approximate_urban_lane_3_5m", "synthetic_gt"]`
- `HomographyCorrespondence`: `image_norm: CornerPair`, `world_m: Point2D`
- `CountingLineConfig`:
  - `line_id: str` (`min_length=1`)
  - `p1_norm: CornerPair`, `p2_norm: CornerPair` (`validator: p1_norm != p2_norm`)
  - `in_label: str = "in"`, `out_label: str = "out"` (`min_length=1`, `validator: in_label != out_label`)
  - `cooldown_sec: FinitePositiveFloat = 3.0`
  - `min_step_px: FiniteNonNegativeFloat = 1.0` *(định nghĩa theo độ phân giải tham chiếu `reference_width/height`)*
- `LaneZoneConfig`:
  - `zone_id: str` (`min_length=1`)
  - `polygon_norm: list[CornerPair]` (`len >= 3` và diện tích shoelace `> 1e-6`)
  - `allowed_classes: tuple[CanonicalClassId, ...] = (0, 1, 2, 3, 4)` (`len >= 1`)
  - `allowed_direction_world: Point2D | None = None` *(nếu khác `None`, bắt buộc `hypot(dx, dy) > 1e-6`)*
  - `speed_limit_kmh: FinitePositiveFloat | None = None`
- `NoStopZoneConfig`:
  - `zone_id: str` (`min_length=1`)
  - `polygon_norm: list[CornerPair]` (`len >= 3` và diện tích shoelace `> 1e-6`)
  - `applicable_classes: tuple[CanonicalClassId, ...] = (0, 1, 2, 3)` (`len >= 1`)
  - `dwell_threshold_sec: FinitePositiveFloat = 5.0`
- `SpeedConfig`:
  - `window_sec: FinitePositiveFloat = 1.2`
  - `min_window_sec: FinitePositiveFloat = 0.4` (`<= window_sec`)
  - `min_samples: Annotated[int, Field(ge=2)] = 5`
  - `min_pair_dt_sec: FinitePositiveFloat = 0.20` (`<= window_sec`)
  - `max_meters_per_pixel: FinitePositiveFloat = 0.35` *(theo pixel tham chiếu)*
  - `max_plausible_kmh: Annotated[float, Field(gt=0.0, le=160.0, allow_inf_nan=False)] = 140.0`
- `ViolationRulesConfig`:
  - `wrong_way_min_angle_deg: Annotated[float, Field(gt=0.0, le=180.0, allow_inf_nan=False)] = 135.0`
  - `wrong_way_min_frames: PositiveInt = 5`
  - `wrong_way_min_dist_m: FinitePositiveFloat = 2.5`
  - `wrong_way_window_sec: FinitePositiveFloat = 5.0`
  - `wrong_lane_min_sec: FinitePositiveFloat = 1.5`
  - `wrong_lane_min_frames: PositiveInt = 5`
  - `illegal_stop_max_kmh: FiniteNonNegativeFloat = 2.0`
  - `illegal_stop_max_drift_m: FinitePositiveFloat = 1.0`
  - `illegal_stop_min_frames: PositiveInt = 5`
  - `overspeed_tolerance_kmh: FiniteNonNegativeFloat = 5.0`
  - `overspeed_min_frames: PositiveInt = 5`
  - `suspect_grace_misses: NonNegativeInt = 1`
  - `resolve_grace_frames: PositiveInt = 5`
- `CameraCalibrationConfig`:
  - `camera_id: str` (`min_length=1`)
  - `calibration_mode: CalibrationMode = "approximate_urban_lane_3_5m"`
  - `reference_width: PositiveInt`, `reference_height: PositiveInt`
  - `correspondences: list[HomographyCorrespondence]` (`len >= 4`)
  - `max_cond_number: FinitePositiveFloat = 1e4`
  - `max_reproj_rmse_m: FinitePositiveFloat = 0.5`
  - `speed_roi_norm: list[CornerPair] = Field(default_factory=list)` *(`len == 0` tắt gate ROI; nếu không rỗng phải `len >= 3` và diện tích `> 1e-6`)*
  - `default_speed_limit_kmh: FinitePositiveFloat = 60.0`
  - `track_stale_sec: FinitePositiveFloat = 2.0`
  - `speed: SpeedConfig`, `violations: ViolationRulesConfig`
  - `counting_lines: list[CountingLineConfig]`, `lane_zones: list[LaneZoneConfig]`, `no_stop_zones: list[NoStopZoneConfig]`
  - `@model_validator`: kiểm tra trùng `line_id` và trùng `zone_id` trong mỗi danh sách.

### 2.2. Output Schemas & Engine Contract (`_StrictModel`, `extra="forbid"`)
- `SpeedRejectReason = Literal["behind_horizon", "outside_roi", "far_field_jacobian", "coasting", "insufficient_window", "implausible_speed"]`
- `SpeedSample`:
  - `track_id: PositiveInt`, `frame_idx: NonNegativeInt`, `ts_ms: NonNegativeInt`
  - `world_xy_m: Point2D | None = None`
  - `meters_per_pixel: FiniteNonNegativeFloat | None = None`
  - `in_speed_roi: bool`
  - `speed_kmh: FiniteNonNegativeFloat | None = None`
  - `rejected_reason: SpeedRejectReason | None = None`
- `FlowCountEvent`:
  - `camera_id: str`, `line_id: str`, `direction: str`
  - `track_id: PositiveInt`, `class_id: CanonicalClassId`, `class_name: CanonicalClassName`
  - `frame_idx: NonNegativeInt`, `ts_ms: NonNegativeInt`, `footpoint_px: Point2D`
- `ViolationType = Literal["WRONG_WAY", "WRONG_LANE", "ILLEGAL_STOP", "OVERSPEED"]`
- `ViolationFsmState = Literal["IDLE", "SUSPECT", "CONFIRMED", "RESOLVED"]`
- `ViolationEvent`:
  - `event_id: str`, `camera_id: str`, `track_id: PositiveInt`
  - `violation_type: ViolationType`, `rule_id: str`
  - `class_id: CanonicalClassId`, `class_name: CanonicalClassName`
  - `plate_text: str | None = None`, `speed_kmh: FiniteNonNegativeFloat | None = None`
  - `world_xy_m: Point2D | None = None`, `bbox_xyxy: BBoxXyxy`
  - `frame_idx: NonNegativeInt`, `ts_ms: NonNegativeInt`
  - `evidence: dict[str, Any] = Field(default_factory=dict)`
- `ViolationPlateUpdate`:
  - `event_id: str`, `camera_id: str`, `track_id: PositiveInt`
  - `plate_text: str`, `frame_idx: NonNegativeInt`, `ts_ms: NonNegativeInt`
- `AnalyticsFrameResult`:
  - `camera_id: str`, `frame_idx: NonNegativeInt`, `ts_ms: NonNegativeInt`
  - `speeds: dict[int, SpeedSample]`
  - `new_flow_events: list[FlowCountEvent]`
  - `new_violations: list[ViolationEvent]`
  - `plate_updates: list[ViolationPlateUpdate]`
  - `flow_totals: dict[str, dict[str, dict[str, int]]]`
  - `active_fsm_states: dict[str, ViolationFsmState]`
- **Engine Signature (`TrafficAnalyticsEngine`):**
  ```python
  class TrafficAnalyticsEngine:
      def __init__(
          self,
          config: CameraCalibrationConfig,
          frame_width: int,
          frame_height: int,
          *,
          logger: StructuredLogger | None = None,
      ) -> None: ...

      def process_frame(
          self,
          tracks: Sequence[TrackState],
          plate_states: Mapping[int, TrackPlateState] | None = None,
          *,
          frame_idx: int,
          ts_ms: int,
      ) -> AnalyticsFrameResult: ...
  ```

---

## 3. Thuật toán Chi tiết (`src/traffic_vn/analytics/`)

### 3.1. `homography.py` — Hiệu chuẩn $H$, Kiểm định `CV_CALIB_001` & Far-Field Jacobian Guard

1. **Kiểm định Vị trí Tổng quát (*General Position*):**
   - Với tập `N` điểm: khi `N == 4`, bắt buộc **cả 4 tam giác** con đều có diện tích `> 1e-4` (trong `[0,1]^2`) và `> 1e-2 m²` (trong hệ thế giới) — chặn triệt để trường hợp 3/4 điểm đồng tuyến. Khi `N > 4`, yêu cầu tồn tại ít nhất một bộ 4 điểm đạt tiêu chuẩn này.
2. **Ước lượng $H$ & Chuẩn hóa Dấu Xạ ảnh ($H \sim -H$):**
   - Tính $H_{\text{raw}} = \text{cv2.findHomography}(src_{\text{px}}, dst_{\text{m}}, \text{method}=0)$. Nếu `H_raw is None` -> raise `AppError(CV_CALIB_001)`.
   - Tính $w'_i = h_{20} u_i + h_{21} v_i + h_{22}$ trên toàn bộ điểm hiệu chuẩn. Do ma trận Homography chỉ xác định sai khác hệ số vô hướng và OpenCV ép `h_22 = 1.0`, mọi camera nhìn xuôi về phía chân trời đều trả $w'_i < 0$ đồng loạt trên toàn bộ điểm mặt đường!
   - Vì vậy **chuẩn hóa dấu `if np.median(w_primes) < 0: H = -H` rồi mới kiểm tra `np.all(w_primes > 1e-6)`** *(vẫn phát hiện được Homography vặn chéo qua đường chân trời do có lẫn dấu âm/dương)*.
3. **Hartley Condition Number & Reprojection RMSE:**
   - Xây dựng chuẩn hóa Hartley đẳng hướng $T_{\text{img}}$ cho `[0, W]x[0, H]` và $T_{\text{world}}$ cho các điểm mét, suy ra $H_{\text{norm}} = T_{\text{world}} \cdot H \cdot T_{\text{img}}^{-1}$ rồi chia chuẩn Frobenius $H_{\text{norm}} \leftarrow H_{\text{norm}} / \|H_{\text{norm}}\|_F$.
   - Yêu cầu `abs(det(H_norm)) > 1e-9`, `np.linalg.cond(H_norm) <= config.max_cond_number`, và `reproj_rmse_m <= config.max_reproj_rmse_m`. Vi phạm -> `AppError(ErrorCode.CV_CALIB_001)`.
4. **Analytic Reference-Scaled Far-Field Guard ($\sigma_{\max}(J_{\text{ref}})$):**
   - Chân xe $p_t = ((x_1 + x_2)/2, y_2)$. Tại điểm có $w' > 10^{-6}$, Jacobian theo pixel hiện hành là:
     $$J_{\text{px}}(u, v) = \frac{1}{w'}\begin{bmatrix} h_{00} - X h_{20} & h_{01} - X h_{21} \\ h_{10} - Y h_{20} & h_{11} - Y h_{21} \end{bmatrix}$$
   - Quy đổi về hệ pixel tham chiếu `(reference_width, reference_height)` để bất biến khi đổi độ phân giải luồng (`4K -> 1080p` hoặc `720p`):
     $$J_{\text{ref}}(u, v) = J_{\text{px}}(u, v) \cdot \begin{bmatrix} W / W_{\text{ref}} & 0 \\ 0 & H / H_{\text{ref}} \end{bmatrix}$$
   - Tính **giá trị kỳ dị lớn nhất (largest singular value)** qua SVD (`np.linalg.svd(J_ref, compute_uv=False)[0]`).
   - Nếu `len(speed_roi_norm) >= 3` và điểm nằm ngoài `speed_roi` -> `outside_roi`.
   - Nếu $\sigma_{\max}(J_{\text{ref}}) > \text{max\_meters\_per\_pixel}$ -> `far_field_jacobian`.

### 3.2. `speed.py` — Sliding-Window Median Speed

1. Bảo toàn tính đơn điệu thời gian theo `track_id`: bỏ qua frame trùng `ts_ms == prev_ts_ms`; reset buffer nếu `ts_ms < prev_ts_ms`.
2. Nếu `track.time_since_update > 0`: **không push** tọa độ coasting, trả giá trị `SpeedSample(..., speed_kmh=None, rejected_reason="coasting")`.
3. Khi hợp lệ (qua horizon, ROI, Jacobian), push `(ts_ms, x_m, y_m)`, cắt bỏ mẫu cũ hơn `ts_ms - int(window_sec * 1000)`.
4. Kiểm tra đủ `len(hist) >= min_samples` và `(hist[-1].ts_ms - hist[0].ts_ms) >= min_window_sec * 1000`, tính trung vị vận tốc trên mọi cặp `(i, j)` có `dt >= min_pair_dt_sec` (fallback `(0, N-1)` nếu mọi cặp đều ngắn hơn `min_pair_dt_sec` nhưng cả cửa sổ đạt `min_window_sec`), kẹp ngưỡng `<= max_plausible_kmh` (`140.0`, hard cap `160.0`).
5. Dọn buffer khi `ts_ms - last_seen_ts_ms > track_stale_sec * 1000`.

### 3.3. `counting.py` — Đếm Lưu lượng Hai chiều (`Line Crossing`)

1. Quy đổi `scaled_min_step_px = line.min_step_px * min(W / W_ref, H / H_ref)`.
2. Giữ neo `anchor_px[track_id]` cho đến khi khoảng cách bước `||curr_px - anchor_px|| >= scaled_min_step_px` mới kiểm tra cắt vạch và cập nhật `anchor_px[track_id] = curr_px` *(tránh xe bò chậm < `1 px/frame` lướt qua vạch mà bị bỏ sót hoàn toàn)*.
3. Kiểm tra cắt vạch bằng quy ước **nửa mặt phẳng mở/đóng (`half-open`)** trên đoạn $(A, B)$:
   - Tính định thức có hướng $\text{orient}(X) = (B - A) \times (X - A)$.
   - Chỉ tính cắt khi `orient(prev) <= 0 < orient(curr)` (`in_label` / `+1`) hoặc `orient(curr) <= 0 < orient(prev)` (`out_label` / `-1`), **và** giao điểm tham số nằm trên đoạn `[A, B]` (`0 <= t <= 1`, `0 <= s <= 1`). Trượt đồng tuyến `orient(prev) == orient(curr) == 0` bị bỏ qua hoàn toàn.
4. `last_cross_ts_ms: dict[tuple[int, str], int]` dùng sự có mặt key (`not in` thay vì sentinel `0` do `ts_ms` hợp lệ bắt đầu từ `0`) để kiểm tra `(ts_ms - last_ts) / 1000.0 >= line.cooldown_sec`.

### 3.4. `violations.py` — Anti-False-Alarm FSM (`IDLE -> SUSPECT -> CONFIRMED -> RESOLVED`)

Quản lý bảng FSM theo khóa `(track_id, violation_type, rule_id)` với cơ chế `track_stale_sec` TTL:
- **`IDLE` -> `SUSPECT`:** Khi điều kiện luật đúng; reset `resolve_miss_streak = 0`. Nếu đang ở `SUSPECT` mà mất tín hiệu `> suspect_grace_misses` (`1`) trước khi đủ ngưỡng -> quay về `IDLE`.
- **`SUSPECT` -> `CONFIRMED`:** Đạt ngưỡng frame/thời gian/khoảng cách -> chuyển `CONFIRMED`, phát **duy nhất 1** `ViolationEvent` (gắn `plate_text` nếu `TrackPlateState.status == "CONFIRMED"`), ghi nhận vào bảng theo dõi biển số trễ (`_confirmed_awaiting_plate`) nếu `plate_text is None`. Khi các frame sau `TrackPlateState` đạt `CONFIRMED`, phát `ViolationPlateUpdate(event_id, ...)` tối đa 1 lần.
- **`CONFIRMED` -> `RESOLVED`:** Khi không còn thỏa điều kiện liên tiếp `>= resolve_grace_frames` (`5`), chuyển `RESOLVED`, xuất hiện trong `active_fsm_states` của frame đó rồi đưa trạng thái về `IDLE` (cộng `episode_idx += 1`) để sẵn sàng bắt lượt vi phạm mới độc lập mà không trùng `event_id`.
- **Chi tiết điều kiện từng luật (chỉ cập nhật tích cực khi `track.time_since_update == 0`):**
  1. **`WRONG_WAY`** (`rule_id = lane.zone_id`): Dùng bộ đệm vị trí thế giới riêng từ `pixel_to_world` (tối đa `wrong_way_window_sec = 5.0s`, **không phụ thuộc `speed_roi_norm`**) -> lấy vector dịch chuyển dài nhất trong cửa sổ sao cho `hypot(dx, dy) >= wrong_way_min_dist_m` (`2.5 m`) và `acos(clip(cos_theta, -1.0, 1.0)) > wrong_way_min_angle_deg` (`135°`) liên tục `>= wrong_way_min_frames` (`5`).
  2. **`WRONG_LANE`** (`rule_id = lane.zone_id`): Chân xe trong `LaneZoneConfig` có `track.class_id not in zone.allowed_classes` liên tục `>= wrong_lane_min_frames` (`5`) và `>= wrong_lane_min_sec` (`1.5s`).
  3. **`ILLEGAL_STOP`** (`rule_id = no_stop_zone.zone_id`): Yêu cầu `world_xy is not None` (`w' > 1e-6`), nằm trong `NoStopZoneConfig` (`class_id in applicable_classes`). Khi vào `SUSPECT`, ghim `suspect_anchor_xy = world_xy`; các frame tiếp theo kiểm tra độ trôi `hypot(world_xy - suspect_anchor_xy) <= illegal_stop_max_drift_m` (`1.0 m`) **và** *(nếu có `speed_kmh != None`)* `speed_kmh <= illegal_stop_max_kmh` (`2.0 km/h`). Nếu trôi vượt `1.0 m` hoặc `speed_kmh > 2.0` -> miss/reset. Đạt đồng thời `>= illegal_stop_min_frames` và dwell `>= dwell_threshold_sec` -> `CONFIRMED`.
  4. **`OVERSPEED`** (`rule_id = "overspeed"` — duy nhất mỗi track tránh tách đôi khi chuyển làn): Tính giới hạn hiệu lực `eff_limit = min((l.speed_limit_kmh for l in containing_lanes if l.speed_limit_kmh), default=config.default_speed_limit_kmh)`. Kích hoạt khi `speed_kmh is not None` và `speed_kmh > eff_limit + overspeed_tolerance_kmh` liên tiếp `>= overspeed_min_frames` (`5`).

---

## 4. Camera Configs & Kế hoạch Kiểm thử (`Exit Gate M4`)

1. 4 YAML `configs/cameras/{vid1908_img0578,vid1908_img0577,vid2107_105650,vid2107_113031}.yaml` (`calibration_mode: approximate_urban_lane_3_5m`).
2. Unit & Property Tests:
   - `tests/unit/test_homography_and_speed.py` (4 YAML load, `CV_CALIB_001` mọi biến thể, `H ~ -H` forward camera test, analytic vs FD SVD Jacobian `< 1e-5`, resolution scaling `4K -> 1080p`, synthetic MAE `< 2.5 km/h` ở `10/15/30 FPS` ±2px jitter, far-field rejection).
   - `tests/unit/test_counting_and_violations.py` (nửa mặt phẳng line crossing, crawl-through slow vehicle, `ts_ms=0` cooldown, 4 luật FSM + 1-frame detector miss TTL + `ViolationPlateUpdate` khi LPR khóa muộn + episode re-arm + `prune_tracks` TTL giải phóng RAM).
   - `tests/unit/test_m4_properties.py` (`hypothesis`: không `NaN`/`Inf`/âm/vượt `max_plausible_kmh`/double emission).
   - `tests/unit/test_import_boundaries.py`: chặn `ultralytics`, `torch` và module offline trong `analytics/`.
3. Benchmarks & Integration:
   - `eval/bench_m4_analytics.py` -> `eval/results/M4_speed_and_fsm_synthetic_eval.json` & `eval/results/M4_vn_analytics_replay.json`.
   - `tests/integration/test_m4_smoke.py`.
   - `./ops/verify.sh`, `pytest tests/integration/ -v`, `qa_gate --all --require-m2`, `Adversarial Branch Auditor M4`, merge `main`.
