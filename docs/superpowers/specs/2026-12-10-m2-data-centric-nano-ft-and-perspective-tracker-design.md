# M2 Design Spec — Data-Centric Nano Fine-Tuning & Perspective-Aware `C-BIoU + NSA` Tracker (`smart-traffic-vn`)

- **Ngày lập:** `2026-12-10` (Đã cập nhật theo Adversarial Spec Audit: `C1–C3`, `M1–M5`, `m1–m2`)
- **Trạng thái:** `Spec Ready (7-Layer Guardrails & Audited — Implementation Deferred to Fresh M2 Session)`
- **Phạm vi Milestone:** `M2` — Nâng cấp ingest Drive public (tải mạng thường không dính quota `gdrive`), vòng lặp **Data-Centric Active Learning (`Hard-Case Miner` + Offline Teacher-Student Distillation)** trên `VID_2107`/`VID_1908`, nâng cấp `YOLO11nDetector`/`OnnxNanoDetector` hỗ trợ song song `80-class COCO` & `6-class Canonical`, Fine-Tune **Nano Vehicle Detector (`E1`)** trên `RTX 5060` local + hợp đồng **Apache-2.0 (`OnnxEndToEndNanoDetector`)**, và **Perspective-Aware `C-BIoU + NSA Kalman`** 4-tầng cho camera góc xiên `10–15 FPS`.

---

## 1. Bối cảnh từ Baseline `M1` & Chiến lược Phần cứng

### 1.1. Bằng chứng định lượng từ `M1` (`00263e3`)
Số đo thực tế của `M1` (`YOLO11n` Zero-Shot + `BaselineByteTrack`) chỉ ra đúng hai điểm nghẽn đã dự báo:
1. **Domain Gap trên giao thông VN (`eval/results/M1_vn_proxy_baseline.json`):**
   - Trên `IMG_0578` (`1080p`): **`low_conf_detection_ratio = 65.36%`** (`[0.25, 0.55)`).
   - Trên `IMG_0577` (`4K`): **`low_conf_detection_ratio = 81.13%`**, dẫn tới phần lớn xe máy không đủ ngưỡng `high_conf=0.55` để kích hoạt track mới (`total_confirmed_tracks = 9` trên 300 frame dù có `4,440` detections `>= 0.25`).
   - Ngoài ra `_read_clip_frames` nạp toàn bộ 300 khung hình 4K vào list khiến `peak_rss_mb = 11,800.52 MiB` -> phải sửa sang **streaming decode** trong `M2`.
2. **Suy giảm tracking ở `10 FPS` (`eval/results/M1_visdrone_b0.json` & `M1_vn_proxy_baseline.json`):**
   - `VisDrone2019-MOT-val`: `HOTA` giảm từ **`22.56%`** (`30 FPS`, `IDSW=54`) xuống **`18.20%`** (`10 FPS`, `IDSW=76`), `IDF1` tụt từ `20.06%` xuống `15.40%`.
   - `IMG_0578` VN Proxy: `track_fragmentation_rate_per_1k_frames` tăng gần gấp đôi từ **`24.561`** (`30 FPS`) lên **`47.059`** (`10 FPS`).

### 1.2. Quyết định Phần cứng Huấn luyện (`Local RTX 5060` vs `Kaggle T4`)
- **Mặc định dùng `RTX 5060` local (`8 GiB` Blackwell `sm_120`):**
  - Toàn bộ pipeline M2 là **All-Nano (`<= 3.0M` params)** với ảnh đầu vào `640x640`: trên `RTX 5060` (`amp=True`), `YOLO11n` train `batch=16..32` chỉ tốn ~`2.5–4.0 GiB` VRAM và nhanh gấp ~2.5×–3.5× `Kaggle T4`, không tốn thời gian upload/download dataset và khép kín ngay vòng `train -> ONNX parity -> ablation`.
  - Offline Teacher (`YOLO11l` / `YOLO11x` ở `imgsz=1280`, `half=True`, `predict` only) chỉ tốn ~`1.5–2.5 GiB` VRAM trên `RTX 5060`.
  - Config YAML vẫn giữ tương thích chuẩn để mang sang `Kaggle T4` nếu cần chạy tách máy sau này.

### 1.3. Non-Goals trong `M2`
- Chưa huấn luyện **4-Corner LPD (`LpD`/`LpV`)**, **Perspective Warp** hay **Nano LPR OCR / Temporal Voting** (thuộc **`M3`**).
- Chưa hiệu chuẩn **Homography** đo tốc độ mặt đường hay FSM vi phạm (thuộc **`M4`**).
- Chưa xuất **TensorRT FP16/INT8**, **OpenVINO IR** hay dựng FastAPI / MediaMTX live server (thuộc **`M5`**).

---

## 2. Public Drive Ingest & Session-Boundary Corpus (`M2`)

### 2.1. Nâng cấp `drive_ingest.py` hỗ trợ link Public (không dính quota `gdrive`)
Hai thư mục Drive của dự án đã được mở **public** (`Anyone with the link`):
- `VID_2107` (`1XxIQckKnaxcQdNUlHv9-rkbWO4J6BZ9m`)
- `VID_1908` (`1XUkgvEYWAj1IF3E6KHsvA9007_v01Ihc`)

Nâng cấp [`src/traffic_vn/data_centric/drive_ingest.py`](../../../src/traffic_vn/data_centric/drive_ingest.py):
- Thêm tham số `download_mode: Literal["auto", "http", "gdrive"] = "auto"`:
  - **`http` (`gdown`):** Tải trực tiếp qua HTTP mạng thường bằng `gdown.download(id=file_id, output=str(tmp_path), quiet=False)` với file `.part` atomic rename — tránh hoàn toàn lỗi `403 RATE_LIMIT_EXCEEDED` của `gdrive` API project quota khi tải liên tiếp file `4–5.8 GB`. Bắt buộc kiểm tra `result is None or not tmp_path.is_file() or tmp_path.stat().st_size == 0` (vì `gdown` thường trả `None` thay vì raise exception khi gặp trang cảnh báo/quota Drive) để chuyển nhánh lỗi `CV_INGEST_001` hoặc fallback sạch.
  - **`auto`:** Skip nếu file đích đã tồn tại và `size > 0`; thử `http` (`gdown`) trước cho file public, nếu `gdown` trả `None`/lỗi thì fallback sang `gdrive readonly download` có bounded retry/backoff (`65s` tối đa 1 lần cho `RATE_LIMIT_EXCEEDED`).
- Nâng cấp `fetch_datasets.py`:
  - Mở rộng `--profile` nhận `choices=["m1-smoke", "m2-corpus", "all"]` và `--config`.
  - Hợp nhất (merge/upsert theo `clip_id`, không ghi đè mất clip M1) vào `data/prepared/vn_clips/manifest.json`.
  - Thêm cờ CLI `--delete-raw-after-slice`: gom nhóm các clip mục tiêu theo `source_file_id` và chỉ xóa file gốc `4–5.8 GB` sau khi **toàn bộ** các clip cùng `source_file_id` đã cắt xong và qua kiểm chứng `ffprobe` + `sha256`.
- Thêm `"gdown>=5.2.0"` vào `dependencies` của `pyproject.toml`.

### 2.2. Khóa phân tách Train / Val / Unseen Test theo Session (`configs/datasets/m2_sources.yaml`)
Tuân thủ tuyệt đối `ADR-003` và `docs/03` (**Zero Frame/Session Leakage**):

| Split | Video nguồn (Drive Folder / File ID) | `session_id` | Mục đích & Chính sách |
|---|---|---|---|
| **`train`** | `VID_2107/20260721_101121.mp4` (`11UeperGg_pCvCkgHJ7CmmZPHFuPhRG_1`, `5.7 GB`) | `vid2107_101121` | Cắt các clip cách nhau **`>= 600.0s`** (`min_gap_sec`) làm bể dữ liệu **Hard-Case Mining & Teacher Pseudo-Label** |
| **`train`** | `VID_1908/20260819_100801.mp4` (`105t7IngDWMu7ad7hb7O7KNfIb-GzLgEn`, `5.8 GB`) | `vid1908_100801` | Bổ sung đa dạng ánh sáng & góc quay ngày `19/08` (cắt cách nhau `>= 600.0s`) |
| **`val`** | `VID_2107/20260721_105650.mp4` (`16BtPWL1yyHOarBQHVlC45ZpHohspRkBr`, `4.3 GB`) + M1 `IMG_0578.MOV` | `vid2107_105650`, `vid1908_img0578` | Session độc lập sau `10:56` dùng đánh giá **Teacher-Silver Val** & **Val VN Proxy** *(cấm tuyệt đối đưa vào train)* |
| **`test` (Hold-out)** | `VID_2107/20260721_113031.mp4` (`19dVOlnM467GKY_Bxqk7ibvP5rpT9lgri`, `4.3 GB`) + M1 `4K_IMG_0577.MOV` | `vid2107_113031`, `vid1908_img0577` | **Unseen Hold-out Benchmark** — chỉ dùng chạy `eval/proxy_metrics.py --splits test` & `bench_m2_ablation.py`, cấm Miner/Teacher/Trainer đọc |

- **Cấm tuyệt đối `test` split trong Mining/Training & Mở rộng `qa_gate.py`:**
  - `HardCaseMiner` và `TeacherLabeler` chỉ chấp nhận clip có `split in {"train", "val"}` (nếu gặp `split == "test"` -> raise ngay `AppError(CV_DATA_001)`).
  - Mở rộng `qa_gate.py` thêm `verify_vehicle_ft_dataset(dataset_dir: Path, clips_manifest: Path | None = None)` và nối vào `--all` (tùy chọn `--vehicle-ft-dir`, chỉ kiểm tra nếu thư mục tồn tại hoặc khi truyền `--require-m2`):
    1. Split `train` và `val` đều không rỗng.
    2. **Zero `session_id` overlap:** Không có `session_id` nào xuất hiện đồng thời ở `train` và `val`, hoặc giữa `train`/`val` với tập `test` của `vn_clips/manifest.json`.
    3. **Zero `sha256` / `pHash(8x8) <= 2` leakage** giữa `train` và `val` (dùng `hash_utils` vectorized).
    4. Toàn bộ nhãn YOLO `.txt` hợp lệ: `class_id in 0..5`, tọa độ chuẩn hóa trong `[0, 1]`, kích thước pixel `>= 8x8 px`.
  - Cập nhật `eval/proxy_metrics.py`: thêm cờ `--splits val test` (mặc định `["val", "test"]`, tự động bỏ qua các clip `split == "train"` để không chạy nhầm trên dữ liệu huấn luyện).

---

## 3. Data-Centric Active Learning & Offline Teacher-Student (`src/traffic_vn/data_centric/`)

### 3.1. `hard_case_miner.py` — Lọc khung hình khó
Chạy model Nano hiện tại (`B0` `OnnxNanoDetector`) + `BaselineByteTrack` ở **full native frame rate** trên từng clip `train` và `val` (để `BaselineByteTrack(effective_fps=clip.fps)` duy trì đúng `lost_track_buffer_sec=2.0`, tránh sai lệch buffer khi bỏ frame), đồng thời chỉ chấm điểm & xét chọn ứng viên tại các frame cách nhau `sample_step` (mặc định `5`):
- Điểm khó của frame ứng viên $f$:
  $$\text{Score}(f) = \alpha \cdot \text{LowConfCount}(f) + \beta \cdot \text{TrackBreakCount}(f) + \gamma \cdot \text{DenseMotorbikeCount}(f)$$
  - `LowConfCount(f)`: số detection có `0.25 <= conf < 0.55`.
  - `TrackBreakCount(f)`: số track `confirmed` vừa biến mất (`expired` sau buffer hoặc đứt trong vùng nội ROI cách biên `>= 5%`) quy chiếu về frame cuối còn thấy.
  - `DenseMotorbikeCount(f)`: số cặp box `motorbike` $(i, j)$ có `IoU >= 0.15` hoặc khoảng cách tâm $< 1.2 \cdot \frac{w_i + w_j}{2}$ *(dùng trung bình cặp $(w_i+w_j)/2$ để box lớn ở tiền cảnh không làm sai lệch cụm xe máy ở hậu cảnh)*.
  - *(Nhánh `LprDisagreementCount` sẽ kích hoạt từ `M3`.)*
- **Temporal NMS & `pHash` Dedup:**
  - Chọn Top-$K$ khung hình điểm cao nhất thỏa khoảng cách thời gian tối thiểu `min_frame_gap >= 15` (`>= 0.5s` ở 30 FPS) trong cùng clip và `pHash(8x8) > 2`, kết hợp với khung hình rải đều (*uniform stratified frames*, tỷ lệ `70% hard / 30% uniform`) để student không quên nền đường bình thường.
  - Lưu ảnh ra `data/prepared/vn_vehicle_ft/images/{train,val}/` kèm `mining_manifest.json` chứa danh sách schema `MinedFrameItem(extra="forbid")`: `image_relpath`, `split` (`"train" | "val"`), `clip_id`, `source_file_id`, `session_id`, `frame_idx`, `timestamp_sec`, `score`, `sampling_reason` (`"hard" | "uniform"`), `sha256`, `phash`.

### 3.2. `teacher_labeler.py` — Offline Teacher Pseudo-Labeling & Spot-Check QA
- **Cô lập bản quyền & đường nóng:** `teacher_labeler.py` chỉ chạy ngoại tuyến trong `data_centric/`, lazy-import `ultralytics` bên trong hàm thực thi, **cấm** import từ `tracking/`, `eval/`, `runtime/`, hay `rtdetr_onnx_adapter.py`.
- Dùng Teacher độ chính xác cao (mặc định `yolo11l.pt` hoặc `yolo11x.pt`, `imgsz=1280`, `half=True` trên `RTX 5060`, `conf=0.35`, `iou=0.60`, `agnostic_nms=False` trên COCO rồi ánh xạ qua `COCO_TO_CANONICAL` về 6 lớp `{0..5}`).
- Lọc hậu xử lý nhãn giả:
  - Loại bỏ box kích thước pixel `< 8x8 px` (`w_px < 8 or h_px < 8`), clip `[0.0, 1.0]`, bỏ box suy biến.
  - Loại bỏ khung hình trống hoàn toàn (hoặc giữ tối đa `5%` background frames sạch có kiểm soát).
- Xuất:
  - `data/prepared/vn_vehicle_ft/labels/{train,val}/*.txt`
  - `data/prepared/vn_vehicle_ft/dataset.yaml` (`names: CANONICAL_CLASSES`)
  - `data/prepared/vn_vehicle_ft/audit_report.json` (`DatasetAuditReport`)
  - `data/prepared/vn_vehicle_ft/spot_check_100.jpg` (contact sheet `100` khung hình ngẫu nhiên vẽ bbox Teacher từ `train`/`val` phục vụ **Human Spot-Check QA**).

### 3.3. Ranh giới đánh giá trung thực (*Honest Evaluation Boundary*)
- **Teacher-Silver Val (`mAP50` trên `vn_vehicle_ft/val`):** chỉ báo cáo là **Distillation Fidelity (`Silver Val`)**, KHÔNG đồng nhất với Human Ground Truth.
- **Human Spot-Check QA (`100` khung hình ngẫu nhiên):** ghi nhận tỷ lệ hộp đúng/lỗi thực tế vào `audit_report.json` & `LESSONS.md`.
- **VN Proxy Metrics (tách rõ `Val VN Proxy`: `IMG_0578`, `20260721_105650` vs `Unseen Hold-out VN Proxy`: `IMG_0577`, `20260721_113031`):** đo tự động bằng `eval/proxy_metrics.py` với streaming frame reader.
- **True Human-GT Anchor (`VisDrone2019-MOT-val`):** đo bằng `TrackEval` chuẩn (`HOTA`, `IDF1`, `MOTA`, `IDSW`).

---

## 4. Nâng cấp Multi-Schema `YOLO11n`/`ONNX`, Fine-Tune `E1` & Hợp đồng `Apache-2.0`

### 4.1. Hỗ trợ song song `80-class COCO` (`B0`) và `6-class Canonical` (`E1`) *(Khắc phục C1)*
Model fine-tuned `E1` trên `vn_vehicle_ft/dataset.yaml` có `nc = 6` (`{0..5}`), nên tensor ONNX có shape **`(B, 10, 8400)`** (`4 + 6 = 10`) thay vì `(B, 84, 8400)`. Do đó bắt buộc cập nhật đồng bộ:
- **`src/traffic_vn/detectors/yolo_adapter.py` (`YOLO11nDetector`):** thêm tham số `class_mode: Literal["auto", "coco", "canonical"] = "auto"`:
  - Khi `"auto"`: đọc `len(model.names)` — nếu `== 6` (hoặc tên khớp `CANONICAL_CLASSES`) dùng ánh xạ đồng nhất `{0..5}`; nếu `== 80` dùng `COCO_TO_CANONICAL`; khác -> raise `AppError(CV_MODEL_001)`.
- **`src/traffic_vn/detectors/onnx_adapter.py` (`decode_yolo_onnx_output` & `OnnxNanoDetector`):** thêm `class_mode: Literal["auto", "coco", "canonical"] = "auto"`:
  - Nếu `arr.shape[0] == 10` (`4 + 6`) -> dùng trực tiếp 6 cột `[4..9]` làm canonical `0..5` (`canonical` mode).
  - Nếu `arr.shape[0] == 84` (`4 + 80`) -> slice `4 + _CANONICAL_COCO_COLS` (`coco` mode).
  - Nếu `arr.shape[0]` không khớp chế độ yêu cầu -> raise `AppError(CV_MODEL_001)`.
- **`eval/check_detector_parity.py`:** truyền `--class-mode` (mặc định `"auto"`) xuống cả `YOLO11nDetector` lẫn `OnnxNanoDetector`.

### 4.2. `train_vehicle.py` — Fine-Tune `YOLO11n` (`E1`)
- Config YAML (`configs/train/yolo11n_vn_e1.yaml`) xác thực bằng `VehicleTrainConfig(extra="forbid")` trong `schemas.py`:
  - Base weights: `models/yolo11n.pt` (`2,624,080` params `<= 3_000_000`)
  - Dataset: `data/prepared/vn_vehicle_ft/dataset.yaml` (bắt buộc gọi `qa_gate.verify_vehicle_ft_dataset()` **trước** epoch 1!)
  - Siêu tham số local `RTX 5060`: `imgsz=640`, `epochs=50`, `batch=16`, `amp=True`, `close_mosaic=10`, `lr0=0.005`, `seed=42`, `device="0"`, `workers=4`.
  - Xuất checkpoint tốt nhất sang `models/yolo11n_vn_e1.pt` và `models/yolo11n_vn_e1.onnx` (`opset=17`, `imgsz=640`, `nms=False`, `simplify=True`, `dynamic=False`).
  - Kiểm chứng bắt buộc sau export:
    1. `check_nano_budget(param_count, onnx_path)` (`<= 3_000_000` params & `<= 12.5 MiB` FP32 ONNX).
    2. `eval/check_detector_parity.py --weights models/yolo11n_vn_e1.pt --onnx models/yolo11n_vn_e1.onnx` (`all_passed: true` trên cả `CPU` & `CUDA`).

### 4.3. `src/traffic_vn/detectors/rtdetr_onnx_adapter.py` — Hợp đồng `Apache-2.0` Sạch Bản quyền *(Khắc phục M5)*
Triển khai `OnnxEndToEndNanoDetector` tuân thủ `Protocol BaseDetector` cho các detector không cần NMS (`RT-DETR` / `DEIMv2-Nano` / `D-FINE` xuất ONNX `Apache-2.0`):
- Hỗ trợ 2 layout tensor đầu ra:
  - Hai tensor: `boxes` `(B, Q, 4)` tọa độ chuẩn hóa `cx, cy, w, h` trong `[0, 1]` + `scores/logits` `(B, Q, C)`.
  - Hoặc tensor gộp `(B, Q, 4 + C)`.
- **Xác định rõ `apply_sigmoid` và `preprocess_mode` (tránh double-sigmoid & sai unscale):**
  - `apply_sigmoid: bool | Literal["auto"] = "auto"`: khi `True` luôn áp `1 / (1 + exp(-x))`; khi `False` dùng thẳng xác suất; khi `"auto"` chỉ áp sigmoid nếu có phần tử `< 0.0` hoặc `> 1.0`.
  - `preprocess_mode: Literal["letterbox", "direct_resize"] = "direct_resize"`:
    - Nếu `"direct_resize"`: scale pixel `(x1, x2) * orig_w`, `(y1, y2) * orig_h`.
    - Nếu `"letterbox"`: un-letterbox chuẩn `(x_norm * imgsz - pad_l) / scale`, `(y_norm * imgsz - pad_t) / scale`.
- Áp dụng `class_map` (`COCO_TO_CANONICAL` hoặc `{0..5}`), lọc `conf >= conf_floor`, gọi `sanitize_raw_detections(...)` + `check_nano_budget(...)`.
- Kiểm chứng contract bằng **real ONNX graph fixture** (`onnx.helper` tạo file `.onnx` thật chạy qua `onnxruntime.InferenceSession`); mọi checkpoint bên ngoài vượt `3_000_000` params / `12.5 MiB` bị chặn bởi `CV_MODEL_005` và ghi trung thực vào `STATUS.md` / `LESSONS.md`.

---

## 5. Perspective-Aware `C-BIoU + NSA Kalman` (`src/traffic_vn/tracking/`)

Mục tiêu: kế thừa lõi toán học từ Project 1 (`edge-mtmc-tracker`), bổ sung điều biến phối cảnh **đối xứng hai phía (track & det)** theo chiều sâu ảnh $y$, **4-stage cascade matching** và **Pre-Predict Velocity-Direction Gate** cho xe máy ở `10–15 FPS` + chế độ `Adaptive Detect Stride`.

### 5.1. Kiến trúc Module (`src/traffic_vn/tracking/`)
1. `kalman_nsa.py`:
   - Kế thừa `ScaleProportionalKalman` 8-state `[xc, yc, w, h, vx, vy, vw, vh]` (`KalmanConfig` validation nghiêm ngặt, Joseph-form covariance update, `coasting_velocity_damping`, `w, h >= 1.0` clamping).
   - NSA adaptive noise scaling: $\alpha_k = \text{clip}\left(\frac{1 - c_k}{c_k},\; \alpha_{\min},\; \alpha_{\max}\right)$ với $R_k = \alpha_k R_0$.
2. `cbiou.py` *(Khắc phục M2)*:
   - Kế thừa `compute_biou_matrix`, `compute_size_ratio_rejection`, và `linear_match` (overflow-safe, `size_ratio_max=2.5`, finite Hungarian assignment).
   - Mở rộng chữ ký: `compute_biou_matrix(boxes_a, boxes_b, beta_a: float | np.ndarray = 0.0, beta_b: float | np.ndarray | None = None)` và `linear_match(..., beta_a=0.0, beta_b=None, extra_disallow_mask: np.ndarray | None = None)`:
     - Khi `beta_b is None` và `beta_a` là scalar, dùng `beta_b = beta_a` (khớp chuẩn Project 1).
     - Khi `beta_a` là vector `(N,)` và `beta_b` là vector `(M,)`, mở rộng đối xứng cả track (`beta_a[:, None]`) lẫn detection (`beta_b[None, :]`) để giữ công bằng giữa mode `perspective_enabled=False` (flat `b_base` trên cả 2 phía) và `perspective_enabled=True` (`b_base * (0.8 + 0.4 * s(y))` trên cả 2 phía!).
     - Mọi phép kiểm tra ngưỡng trong `_expand_scaled_axis` / `_compute_biou_core` dùng `np.any(...)` thay cho `if beta > ...` để an toàn 100% với mảng `(N,)`/`(M,)` ở tọa độ lớn.
3. `perspective_tracker.py`: `PerspectiveCBIoUTracker` *(Khắc phục C2, C3, M3)*:
   - Tuân thủ `TrackerProtocol` chung với `BaselineByteTrack`: `update(detections, frame_idx, ts_ms, frame_wh=None) -> list[TrackState]`, `predict_only(frame_idx, ts_ms, frame_wh=None) -> list[TrackState]`, `reset() -> None`.
   - Quản lý vòng đời `_Tracklet` gồm: `track_id`, `class_id`, `mean`, `cov`, `last_obs_xy` (lưu **tâm quan sát trước predict**!), `conf`, `hits`, `age_frames`, `time_since_update`, `confirmed`.
   - **Hệ số phối cảnh chuẩn hóa (`y_foot = yc + 0.5 * h` = `xyxy[3]`):**
     - Ràng buộc config: `0.0 <= y_horizon < y_near <= 1.0`.
     - Khi `frame_wh is not None` (`frame_h > 0`):
       $$y_{\text{norm}} = \text{clip}\left(\frac{y_{\text{foot}}}{H_{\text{frame}}},\; 0.0,\; 1.0\right), \qquad s(y) = \text{clip}\left(\frac{y_{\text{norm}} - y_{\text{horizon}}}{y_{\text{near}} - y_{\text{horizon}}},\; 0.25,\; 1.25\right)$$
       $$\beta_2(y) = b_{\text{base}} \cdot (0.8 + 0.4 \cdot s(y))$$
     - Khi `frame_wh is None` hoặc `perspective_enabled = False`: dùng hệ số đồng nhất $\beta_2 = b_{\text{base}}$ (không bao giờ chia `None` hay `0`).
   - **Matching 4 tầng theo từng lớp (`0..5`) — khớp cấu trúc cascade của Project 1 `improved_tracker.py`:**
     - **Stage 1 (`confirmed_active` vs `high_dets >= high_conf`):** `beta = beta_1 (0.15)`, `min_biou = 0.20`, `size_ratio_max = 2.5`.
     - **Stage 2 (`unmatched_active_s1 + lost_tracks` vs `rem_high_dets`):** **khôi phục chuyển động nhanh & mất dấu ở `10–15 FPS`** với **`beta_2(y)`** (hoặc `b_base` khi tắt perspective), `min_biou = 0.15`, `size_ratio_max = 2.5`, kèm **Pre-Predict Velocity-Direction Cosine Gate**.
     - **Stage 3 (`unmatched_active_s2` vs `low_dets [conf_low, high_conf)`):** `beta = beta_2(y)` (hoặc `beta_1`), `min_biou = 0.20`, `size_ratio_max = 2.5`, kèm Direction Gate.
     - **Stage 4 (`tentative_tracks` vs `rem_high_dets_s2`):** `beta = beta_1 (0.15)`, `min_biou = 0.20`, tăng `hits` và nâng lên `confirmed` khi `hits >= min_consecutive_frames`; mọi `rem_high_dets >= activation_thres` còn lại khởi tạo track mới.
   - **Pre-Predict Velocity-Direction Cosine Gate (Khắc phục C3):**
     - Chỉ kích hoạt cho track đã có đủ lịch sử (`hits >= min_consecutive_frames`) và vận tốc Kalman ổn định $\|v\| = \sqrt{v_x^2 + v_y^2} \ge v_{\min}$ (mặc định `2.0 px/frame`).
     - Vector dịch chuyển thực đo được tính từ **tâm quan sát gần nhất trước khi predict** (`last_obs_xy`): $\Delta p = (x_{\text{det}} - x_{\text{prev}},\; y_{\text{det}} - y_{\text{prev}})$.
     - Nếu $\|\Delta p\| > 0.25 \cdot w_{\text{trk}}$ và $\cos\theta = \frac{v \cdot \Delta p}{\|v\|\,\|\Delta p\|} < \cos(120^\circ) = -0.5$, đưa vào `extra_disallow_mask` chặn ghép trước Hungarian — triệt tiêu nhảy ID sang xe đi song song/ngược chiều mà **không** phạt oan xe đang giảm tốc!
   - **`predict_only(frame_idx, ts_ms, frame_wh=None)`:** Gọi `kf.predict(..., is_lost=True)` (áp `coasting_velocity_damping`) và clamp `xyxy` trong `frame_wh` bảo toàn `x1 < x2, y1 < y2`.
4. `factory.py`: `create_tracker(cfg: TrackerConfig) -> TrackerProtocol` hỗ trợ `"baseline_bytetrack"`, `"cbiou_nsa"` (`perspective_enabled=False`), và `"perspective_cbiou_nsa"` (`perspective_enabled=True`).

---

## 6. Guardrails 7 Lớp, Ablation Harness & `M2 Exit Gate`

### 6.1. Ma trận 7-Layer Guardrails trong `M2`
- **Layer 1 (Codebase Shape):**
  - Config schemas `extra="forbid"` (`MinerConfig`, `TeacherLabelConfig`, `VehicleTrainConfig`, `PerspectiveTrackerConfig`, `TrackerConfig`) đặt trong `src/traffic_vn/schemas.py` (tách khỏi các module import `ultralytics`) và `TrackerProtocol` thống nhất `BaselineByteTrack` & `PerspectiveCBIoUTracker`.
- **Layer 2 (Static Analysis — Khắc phục M1):**
  - `pyproject.toml`: tách riêng rule `TID251` hoặc mở rộng `banned-api` cấm `traffic_vn.data_centric.teacher_labeler` và `traffic_vn.data_centric.train_vehicle` bị import từ `tracking/`, `eval/`, `detectors/`, `runtime/`, kết hợp test kiểm chứng AST ranh giới `ultralytics` trên toàn repo (`src/`, `eval/`, `tests/`) để `per-file-ignores` không vô tình vô hiệu hóa cấm `cv2.imshow` trong các file training/labeling.
  - `mypy --strict` sạch trên toàn bộ `src/traffic_vn/`.
- **Layer 3 (Testing — CPU-CI `< 15s` + Real Fixtures + Property Tests):**
  - `tests/unit/test_drive_http_and_miner.py`: test `gdown`/HTTP (`None` return & fallback/backoff), `HardCaseMiner` trên clip `.mp4` thật (cấm `split == "test"`, temporal NMS + `pHash` dedup, schema `MinedFrameItem`), và `verify_vehicle_ft_dataset` bắt session/`test`/`pHash` leak (`CV_DATA_001`).
  - `tests/unit/test_detectors_and_parity.py`: bổ sung test `(1, 10, 8400)` 6-class canonical cho `OnnxNanoDetector` / `decode_yolo_onnx_output` và `class_mode="auto"`.
  - `tests/unit/test_rtdetr_onnx_adapter.py`: tạo **ONNX graph thật** bằng `onnx.helper` (xuất `(1, Q, 4)` + `(1, Q, C)`), chạy qua `OnnxEndToEndNanoDetector` (`CPUExecutionProvider`), test `apply_sigmoid="auto"` vs `False`, `letterbox` vs `direct_resize`, `CV_MODEL_005`, và `validate_detections`.
  - `tests/unit/test_perspective_tracker.py`: test `ScaleProportionalKalman`, `BIoU` đối xứng `beta_a`/`beta_b`, `Size-Ratio Guard`, Stage 2 `high_conf` fast-motion recovery, Pre-Predict Direction Cosine Gate (chặn ngược hướng nhưng **không** chặn xe giảm tốc!), `frame_wh=None` fallback, `predict_only()` damping/clamping, và 3-way `factory.py`.
  - `tests/unit/test_m2_properties.py` (`hypothesis`):
    1. `s(y)` đơn điệu không giảm và luôn nằm trong `[0.25, 1.25]` với mọi $y \in \mathbb{R}$.
    2. `compute_biou_matrix` với vector `beta_a >= 0, beta_b >= 0` luôn hữu hạn trong `[0.0, 1.0]`, không `NaN`/`Inf` kể cả box suy biến hoặc tọa độ cực lớn (`1e155`).
    3. `ScaleProportionalKalman` qua chuỗi `predict` / `update` bất kỳ luôn giữ ma trận hiệp phương sai đối xứng, PSD và `w >= 1.0, h >= 1.0`.
    4. `PerspectiveCBIoUTracker.predict_only()` luôn trả `TrackState` hợp lệ nằm gọn trong `frame_wh`.
- **Layer 5 (Runtime Checks):**
  - `train_vehicle.py` bắt buộc gọi `qa_gate.verify_vehicle_ft_dataset()` trước epoch 1 và `check_nano_budget()` + `evaluate_parity()` sau export.
  - Sửa `eval/proxy_metrics.py` đọc video theo **streaming generator** từng run (không giữ mảng 300 frame 4K trong RAM -> giảm `peak_rss_mb` 4K từ `11.8 GiB` xuống `< 1.5 GiB`) và mặc định `--splits val test`.
- **Layer 6 (`./ops/verify.sh` & CI):** Toàn bộ unit + property tests chạy `< 15s` trên `--extra cpu`.

### 6.2. Pure NumPy/SciPy Detection Evaluator & `M2 Exit Gate`
- **`eval/det_metrics.py` (không dùng `ultralytics` — tuân thủ `TID251`):**
  - Đọc nhãn ground-truth / Silver Val YOLO `.txt` của `vn_vehicle_ft/val` và nhận đầu ra `BaseDetector.predict()` để tính `mAP50`, `mAP50(motorbike)` và `mAP50-95` chuẩn COCO 101-point interpolation bằng pure NumPy/SciPy (có unit test đối chiếu).
- **`eval/bench_visdrone_b0.py` & `eval/bench_m2_ablation.py`:**
  - Mở rộng benchmark trên `VisDrone2019-MOT-val` ở cả **`30 FPS` (`step=1`)**, **`15 FPS` (`step=2`)**, và **`10 FPS` (`step=3`)** qua `TrackEval`, xuất 2 artifact JSON tái lập:
    1. `eval/results/M2_detector_ablation.json`: `B0` vs `E1` trên `vn_vehicle_ft` Silver Val (`eval/det_metrics.py`) + `VisDrone` (`DetA`) + `Val VN Proxy` (`IMG_0578`, `20260721_105650`) + `Unseen Hold-out VN Proxy` (`IMG_0577`, `20260721_113031`).
    2. `eval/results/M2_tracker_ablation.json`: 3-way ablation (`BaselineByteTrack` vs `C-BIoU+NSA` vs `Perspective-Aware C-BIoU+NSA`) trên cả `B0` và `E1` ở `30 / 15 / 10 FPS` (`VisDrone`) và `30 / 10 FPS` (`VN Proxy`).

**Điều kiện bắt buộc để đóng `M2` (`Exit Gate`):**
1. `./ops/verify.sh` PASS hoàn toàn (`ruff`, `TID251`, `mypy --strict`, `pytest tests/unit`).
2. `qa_gate --all` PASS (`zero session_id / <600s gap / pHash<=2 / test-split leakage`) trên `vn_vehicle_ft`, `lpd`, `lpr`, `vn_clips`.
3. `YOLO11n_vn_e1` thỏa All-Nano (`<= 3_000_000` params, `<= 12.5 MiB` FP32 ONNX) và PASS **4-Gate ONNX Parity** (`CPU` & `CUDA`).
4. **Cải thiện định lượng thực chứng:**
   - `E1` giảm rõ rệt `low_conf_detection_ratio` và cải thiện `Silver Val mAP50` / `VN Proxy` so với `B0`.
   - **Perspective-Aware `C-BIoU + NSA`** giảm `IDSW` hoặc tăng `HOTA`/`IDF1` ở `10–15 FPS` so với `BaselineByteTrack` trên `VisDrone2019-MOT-val`, và cải thiện/giữ ổn định `VN Proxy Frag Rate`.
5. `STATUS.md` (mục `2.1`, `2.2`) & `LESSONS.md` được cập nhật chỉ bằng số đo thật kèm Git SHA và artifact JSON, qua Adversarial Whole-Branch Audit trước khi merge vào `main`.
