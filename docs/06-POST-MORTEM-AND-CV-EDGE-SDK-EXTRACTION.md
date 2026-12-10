# 06 — Post-Mortem Audit (`M0–M6`) & Bản thiết kế Trích xuất `cv-edge-sdk` (`smart-traffic-vn`)

- **Ngày chốt:** `2026-12-10`
- **Phạm vi:** Tổng kết nghiệm thu toàn bộ Project 2 (`smart-traffic-vn`) từ `M0` đến `M6` và chốt danh mục thành phần dùng chung với Project 1 (`edge-mtmc-tracker`) để trích xuất sang thư viện **`cv-edge-sdk`** (Shared Phase).

---

## 1. Bảng đối chiếu KPI PRD (`docs/01`) vs Số đo Thực tế (`M1–M6`)

| Hạng mục KPI (`docs/01` §4) | Ngưỡng mục tiêu | Kết quả thực đo | Trạng thái | Git SHA / Artifact đối chứng |
|---|---|---|---|---|
| **Kích thước All-Nano** | `<= 3.0M` params/stage; ONNX `< 12.5 MiB` FP32 / `< 5–10 MiB` FP16 | Veh `E1`: `2.64M` (`10.17 MiB` ONNX / `7.36 MiB` TRT FP16); LPD `4-Corner`: `2.68M` (`10.35 MiB` / `8.38 MiB` FP16); OCR: `1.47M` (`5.63 MiB` / `3.61 MiB` FP16) — tổng FP16 `.engine` `19.348 MiB` | **PASS** | `aec0ff5`, `000a711`, `a47039c` · [M5_edge_profiles_benchmark.json](../eval/results/M5_edge_profiles_benchmark.json) |
| **Vehicle Det (`VN Silver Val`)** | `>= +8% mAP50` so với `YOLO11n` Zero-Shot (`B0`) | `mAP50`: `0.3533 -> 0.4938` (**`+14.05 pt`**); `motorbike`: `0.3541 -> 0.6719` (**`+31.78 pt`**); `mean_low_conf`: `73.14% -> 46.86%` | **PASS** | `aec0ff5` · [M2_detector_ablation.json](../eval/results/M2_detector_ablation.json) |
| **Perspective Tracking (`10 FPS`)** | Giảm `IDSW`/tăng `HOTA` so với `ByteTrack` & giảm VN Frag/Ghost | `VisDrone 10 FPS`: `HOTA` `18.20 -> 20.04%` (`B0`), `17.65 -> 19.82%` (`E1`, `+2.17 pt`); giảm VN Proxy Frag & Ghost trên cả 4 clip | **PASS** | `aec0ff5` · [M2_tracker_ablation.json](../eval/results/M2_tracker_ablation.json) |
| **4-Corner LPD (`LpD`/`LpV`)** | `mAP50 >= 0.90` + góc 4 điểm ổn định | `mAP50 = 0.9844` (`LpD=0.9901`, `LpV=0.9788`), `Pose mAP50 = 0.989`, corner error `0.02809` (`2.81%` diag) | **PASS** | `000a711` · [M3_lpd_ablation.json](../eval/results/M3_lpd_ablation.json) |
| **LPR Temporal Voting & Warp** | Nghiêng `>= +10%`; Regex `>= 85%` | Tilt `±25°`: **`0.3000 -> 0.5800` (`+28.00 pt`)**; Static Val `H>=20px`: `0.6400 -> 0.7482`; 7-frame Noisy Voting `VN-Regex`: `0.9720 -> 0.9920` | **PASS** | `000a711` · [M3_lpr_ablation.json](../eval/results/M3_lpr_ablation.json) |
| **Lazy LPR Savings** | Giảm `>= 75%` lần gọi LPD+OCR | **`95.95%–99.54%`** (E2E GPU TRT `63b4378`) / **`95.04%–99.53%`** (ORT CUDA `M3`) | **PASS** | `000a711`, `63b4378` · [M6_e2e_verification.json](../eval/results/M6_e2e_verification.json) |
| **Homography Speed & Far-Field Guard** | Lọc nhiễu vùng xa, 0 tốc độ ảo `> 160 km/h`, MAE thấp | Synthetic GT (`10/15/30 FPS`, `±1.5px`): **`MAE = 0.207 km/h`**; Far-field Guard chặn `30/30` (vs `24/30` ảo max `1809.47 km/h`); 4 clip VN photogrammetric (`p50=27.7–34.3 km/h`, `0 > 160 km/h`) | **PASS** | `63b4378` · [M4_speed_and_fsm_synthetic_eval.json](../eval/results/M4_speed_and_fsm_synthetic_eval.json) · [M4_vn_analytics_replay.json](../eval/results/M4_vn_analytics_replay.json) |
| **Edge Speed (`GPU` & `CPU`) + Soak** | GPU `>= 25–60 FPS`; CPU `>= 12–15 FPS`; Soak ổn định | **GPU (`NVDEC+TRT FP16`)**: **`48.00–83.91 FPS`** (`M6` E2E full 4 clips + HUD JPEG + WAL + Rerun) / `55.88–84.71 FPS` (`M5`); **CPU (`OpenVINO IR + Stride=3 + MotionGate`)**: **`43.65–180.80 FPS`** (`M6`) / `60.95–80.61 FPS` (`M5`); **1,800-frame Soak**: **`0.0 MiB` RSS/VRAM drift** | **PASS** | `a47039c`, `63b4378` · [M5_edge_profiles_benchmark.json](../eval/results/M5_edge_profiles_benchmark.json) · [M5_soak_test.json](../eval/results/M5_soak_test.json) · [M6_e2e_verification.json](../eval/results/M6_e2e_verification.json) |

---

## 2. Post-Mortem Audit — Thành công, Sự cố Đã Khắc phục & Guardrails

### 2.1. Những quyết định kiến trúc mang lại lợi thế lớn nhất
1. **7-Layer Deterministic Guardrails (`./ops/verify.sh` + AST Import Boundaries + Adversarial Spec/Branch Auditors):** Bắt được ngay trên máy dev và CI nhiều lỗi ẩn khó tìm: `ultralytics` symlink directory resolution bug (`lpd_box_view`), `ffmpeg` stderr pipe deadlock tiềm ẩn, `predict_only()` xóa nhầm track thử khi `detect_stride >= 3`, `H ~ -H` dấu xạ ảnh trên camera xuôi, và `LiveFrameHub` chưa nối trong `run_demo.sh`.
2. **Data-Centric Active Learning không rò rỉ Session (`M2`):** Chỉ từ `560 train / 191 val` khung hình khó chọn lọc bằng `HardCaseMiner` + pHash + Teacher `YOLO11l` (`1280px`), `YOLO11n_vn_e1` tăng `motorbike mAP50` từ **`0.3541` lên `0.6719`** trong đúng 50 epochs trên 1 GPU `RTX 5060` 8 GiB, chứng minh dữ liệu sạch đúng domain hiệu quả hơn nhiều so với kéo bộ dataset ngoài kém chất lượng.
3. **4-Corner Rectification + 3x3 ResNet-Lite CRNN (`M3`):** Khi crop gốc `wirqhuy` bị nghiêng, tách 2 dòng trực tiếp theo `aspect_ratio < 2.2` làm rách biển 1 dòng (`0.4737`). Đưa `lpd_pose_4corner` vào nắn phối cảnh 4 điểm trước khi tách 2 dòng và nâng CNN lên ResNet-Lite BiGRU (`1.47M`) đẩy độ chính xác `±25°` lên gấp đôi (`0.3000 -> 0.5800`).
4. **Precision Gate `CV_MODEL_004` chống ngộ nhận `INT8 PTQ` (`M5`):** Thực nghiệm thật chứng minh `TRT FP16` giữ gần như nguyên độ chính xác (`-0.0001` Det, `0.0000` LPD, `-0.0023` OCR), trong khi `PTQ INT8` đánh sập `YOLO11n` (`0.4938 -> 0.0759`) và `BiGRU CTC OCR` (`0.6811 -> 0.0000`). Cơ chế gate tự động phát `CV_MODEL_004` và fallback về `trt_fp16` bảo vệ hệ thống không bao giờ triển khai model sụt chất lượng.

### 2.2. Những hạn chế minh bạch (Known Limitations)
- **Homography xấp xỉ mặt đường:** Bộ camera YAML mặc định dùng `calibration_mode: approximate_urban_lane_3_5m` (ước lượng chuẩn `3.5 m/làn`) do video Drive không có súng bắn tốc độ / trắc địa mặt đường. Triển khai thực địa cần đo 4 điểm thực trên mặt đường thực tế (`surveyed_ground_truth`) cho từng camera.
- **LPR trên CPU `detect_stride=3` với góc rộng:** Khi detector chạy thưa mỗi 3 frame ở độ phân giải hạ `1280x720`, số lần thu thập frame đạt chuẩn Best-Zone cho một xe đi nhanh giảm hơn so với `1080p/4K @ 30 FPS`, dẫn đến ít track khóa `CONFIRMED` kịp trong cửa sổ clip 10s (`vid1908_img0577`: `0` biển CPU vs `10` GPU, tốc độ cực đại `35.34` vs `35.47 km/h` và tổng `flow_events` khớp tuyệt đối `28` vs `28`).

---

## 3. Danh mục Trích xuất **`cv-edge-sdk`** (Shared Phase sau Project 2)

Bảng phân định rạch ròi giữa thành phần dùng chung giữa **Project 1 (`edge-mtmc-tracker`)** và **Project 2 (`smart-traffic-vn`)** sẽ đưa vào `cv-edge-sdk`, với logic nghiệp vụ đặc thù giữ lại trong từng repo:

| Nhóm Module | Ký hiệu / File nguồn tại `smart-traffic-vn` | Hành động Shared Phase | Lý do & Ràng buộc |
|---|---|---|---|
| **Structured Logging & Errors** | `src/traffic_vn/logging_utils.py`, `src/traffic_vn/errors.py` (`ErrorCode`, `AppError`, `scrub_secrets`, rate-limit 10s) | **Extract -> `cv_edge_sdk.observability`** | Chuẩn hóa 100% giữa P1 & P2 (`CV_*`, JSON 1 dòng, mask RTSP/Kaggle/Bearer secrets) |
| **Inference Runners & Budget** | `src/traffic_vn/runtime/backends.py` (`TensorRunner`, `OnnxTensorRunner`, `OpenVinoTensorRunner`), `trt_backend.py` (`TrtTensorRunner`), `detectors/budget.py` | **Extract -> `cv_edge_sdk.inference`** | Tách sạch `onnxruntime`, `openvino`, `tensorrt 10.x` (`torch` isolated chỉ ở `trt_backend`) |
| **Media Ingest & MotionGate** | `src/traffic_vn/runtime/ingest.py` (`FFmpegVideoSource`, `OpenCvVideoSource`, `CV_INGEST_001/002`), `runtime/motion_gate.py` | **Extract -> `cv_edge_sdk.ingest`** | Tái sử dụng trực tiếp `stderr` daemon drain, resize sync, NVDEC CPU fallback & `MotionGate` |
| **Tracking Core (`C-BIoU + NSA`)** | `src/traffic_vn/tracking/{kalman_nsa,cbiou,perspective_tracker}.py` (`TrackerProtocol`, `is_stride_skip`) | **Extract -> `cv_edge_sdk.tracking`** | Kết hợp NSA Kalman + C-BIoU từ P1 với `PerspectiveScaleHook` + `is_stride_skip` từ P2 |
| **Export & Precision Gate** | `ops/export_nano.py` (`build_trt_engine`, `export_openvino_ir`, `PrecisionGateReport` `CV_MODEL_004`) | **Extract -> `cv_edge_sdk.export`** | Tham số hóa preprocessor & evaluator callback để dùng chung giữa Det / ReID / LPD / OCR |
| **WAL Store & Telemetry Sink** | `src/traffic_vn/runtime/storage.py` (base WAL/RLock helper), `runtime/pipeline.py` (`LiveFrameHub`) | **Extract base -> `cv_edge_sdk.runtime`** | Tách wrapper `SQLiteWalConnection` & `LiveFrameHub`; bảng nghiệp vụ (`flow`, `plates`, `violations`) giữ tại app |
| **Nghiệp vụ đặc thù VN** | `lpr/*` (4-corner warp, 2-line split, `VN_OCR_ALPHABET`, VN Grammar), `analytics/{homography,speed,counting,violations}`, `data_centric/*` | **Keep in `smart-traffic-vn`** | Logic riêng miền bài toán giao thông Việt Nam, không nhồi nhét vào SDK chung |
