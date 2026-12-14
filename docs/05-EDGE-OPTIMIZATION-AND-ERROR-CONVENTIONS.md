# 05 — Edge Optimization, Hardware Profiles & Error Conventions (`smart-traffic-vn`)

> Tài liệu này kết hợp chiến lược tối ưu phần cứng **Edge GPU (`RTX 5060` / `Jetson`) + Edge CPU/NPU (`ONNX Runtime` / `OpenVINO`)** và bộ quy chuẩn **Mã lỗi, Structured JSON Logging, Secret Scrubbing** kế thừa đồng bộ từ `AI-Engineer-CV-Roadmap/CONVENTIONS.md`.

---

## 1. Chiến lược tối ưu cho Edge GPU, CPU & NPU

### 1.1. Nguyên tắc "Đừng ép CPU làm việc thừa"
Một sai lầm phổ biến là chạy AI detection trên CPU ở đủ 30 FPS rồi để pipeline rơi xuống `0.2 FPS`. Trong `smart-traffic-vn`, hiệu năng thực tế trên Edge được bảo đảm nhờ **4 lớp tối ưu**:

1. **Ràng buộc All-Nano (`<= 3M` params/stage):** Giảm `FLOPs` xuống ~5–15% so với model Medium/Large mà vẫn giữ độ chính xác cao nhờ fine-tune đúng domain giao thông VN.
2. **Tách nhịp Detector khỏi nhịp Tracker (`Adaptive Detect Stride`):**
   - Tracker (`C-BIoU + NSA Kalman`) tốn `< 0.1 ms/frame` nên có thể chạy `30 FPS` trên CPU thường.
   - Ở **Profile B (CPU/NPU)**, Detector chỉ cần chạy **5–10 FPS** (mỗi 3–6 frame) — độ chính xác tracking và đếm xe hầu như không suy giảm ở giao thông đô thị, nhưng tải AI giảm ngay **3x–6x**.
3. **Motion Gate nhẹ:** Ở khung giờ vắng xe ban đêm hoặc khi toàn ROI tĩnh, bỏ qua bước gọi Detector.
4. **Lazy Best-Zone LPR + Early-Exit:** Chỉ gọi LPD+OCR vài lần mỗi chiếc xe và khóa ngay khi Temporal Voting đủ tin cậy — tránh tình trạng chạy OCR liên tục 30 lần/giây cho cả hàng chục chiếc xe đứng chờ đèn đỏ.

### 1.2. Cấu hình Export & Quantization Gate theo từng Runtime

| Runtime Đích | Định dạng Model | Precision mặc định | Cổng kiểm soát chất lượng (`Precision Gate`) |
|---|---|---|---|
| **RTX 5060 (`sm_120`) / Jetson** | TensorRT `10.8+` (`.engine`) via Python `trt.Builder` | **`FP16`** | Nếu bật `INT8` PTQ: bắt buộc `ΔmAP50 <= 1.5%` (Det/LPD) và `ΔExactMatch <= 1.5%` (OCR); nếu rớt ngưỡng -> phát lỗi `CV_MODEL_004` và tự động fallback về `FP16` |
| **Intel CPU / NPU / Edge x86** | OpenVINO IR (`.xml`/`.bin`) hoặc ONNX Runtime (`int8`/`fp16`) | `FP32` / `INT8` (QAT/calibrated) | Cũng đi qua `CV_MODEL_004` Precision Gate trên VN Val split trước khi kích hoạt `INT8` |
| **Embedded NPU (RK3588 / Hailo-8)** | ONNX `opset 17` tĩnh (static shape, tránh dynamic shape phức tạp ở biên) | `INT8` / `FP16` (theo compiler đích) | Export ONNX sạch không dùng toán tử custom ngoài chuẩn ONNX; cung cấp bộ ảnh calibration đại diện cho giao thông VN |

---

## 2. Bảng mã lỗi chuẩn (`CV_<SUBSYSTEM>_<3-DIGIT>`)

Đồng bộ chặt với [edge-mtmc-tracker/docs/09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md](https://github.com/nkthienai-lucky/edge-mtmc-tracker/blob/main/docs/09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md) và mở rộng thêm phân hệ riêng cho **LPR (`CV_LPR_*`)**, **Homography (`CV_CALIB_*`)** và **Data-Centric (`CV_DATA_*`)**:

| Mã lỗi | Phân hệ | Điều kiện kích hoạt | Hành vi phục hồi (Graceful Degradation) |
|---|---|---|---|
| `CV_INGEST_001` | Ingest / RTSP / Drive / Kaggle | Mất kết nối RTSP, file video hỏng, hoặc lỗi tải `gdrive`/Kaggle (`401`/`403`/timeout) | Reconnect backoff có jitter (`1s..30s`) hoặc dừng ingest clip/dataset lỗi (không rò token) |
| `CV_INGEST_002` | `NVDEC` Hardware Decode | Lỗi `ffmpeg` NVDEC hoặc GPU codec tràn slot | Ghi cảnh báo 1 lần/10s, fallback sang CPU decode nếu được phép |
| `CV_MODEL_001` | Model Load / Export | Không tìm thấy file `.onnx`/`.engine`/`.xml` hoặc sai schema đầu ra | Dừng khởi động fail-fast với thông báo đường dẫn rõ ràng |
| `CV_MODEL_002` | Inference Runtime | OOM GPU/RAM hoặc lỗi thực thi TensorRT / ORT / OpenVINO | Giảm micro-batch size LPR về `1` hoặc fallback backend an toàn |
| `CV_MODEL_004` | **Precision Gate (`INT8`)** | Model `INT8` sụt `mAP50 > 1.5%` hoặc `OCR ExactMatch > 1.5%` so với `FP32`/`FP16` | **Từ chối deploy `INT8`**, ghi ledger `LESSONS.md`, tự động fallback về `FP16` |
| `CV_MODEL_005` | **All-Nano Budget Gate** | Số tham số vượt ngưỡng Nano (`> 3.0M`) hoặc file ONNX `FP32` vượt `12.5 MiB` | Từ chối nạp/triển khai model vi phạm ngân sách Nano (fail-fast) |
| `CV_TRACK_001` | Perspective Tracker | Phát hiện NaN/Inf hoặc bounding box bất hợp lệ từ detector | Lọc bỏ box lỗi trước khi nạp vào Kalman, bảo toàn trạng thái track |
| `CV_LPR_001` | 4-Corner LPD / Warp | 4 điểm góc suy biến (diện tích `< min_area` hoặc đa giác tự cắt) | Hủy lần đọc crop này, không đưa rác vào Temporal Voting |
| `CV_LPR_002` | OCR / VN Regex | Toàn bộ ứng viên của track đều vi phạm VN Regex và độ nét thấp | Trả trạng thái `UNCONFIRMED` (không tự chế ký tự ngoài regex) |
| `CV_CALIB_001` | Homography Calibration | Ma trận $H$ suy biến (`cond(H)` quá lớn) hoặc điểm chân ngoài `Speed ROI` | Đánh dấu tốc độ `null`, tuyệt đối không xuất số tốc độ ảo `> 160 km/h` |
| `CV_DATA_001` | Data-Centric QA / Split | Phát hiện trùng `pHash`, rò rỉ `session/video_id` giữa `train`/`val`, hoặc slug dataset ngoài allowlist đã khóa | Dừng tiến trình chuẩn bị/train ngay lập tức (`fail-fast`), in danh sách ID vi phạm |
| `CV_API_001` | FastAPI / Web UI | Lỗi truy vấn SQLite WAL hoặc WebSocket client nghẽn | Ngắt client WS chậm (drop old frame), bảo toàn luồng AI chính |
| `CV_REID_001` | Re-ID Embedder & Parity | Thiếu checkpoint Re-ID, sụp biểu diễn (`collapse`), hoặc sai lệch cosine parity TRT/ONNX | Fail-fast ở load/export (`P1`); không promote trọng số Re-ID lỗi lên Multi-Cam MTMC |
| `CV_MTMC_001` | Multi-Cam MTMC Associator | Chuyển cam bất hợp lý (trùng biển số sai hình thái / vi phạm travel-time) hoặc gallery vector lỗi | Reject ghép nhầm global ID (`P2`), ghi cảnh báo rate-limited & giữ track ID cục bộ |

---

## 3. Structured JSON Logging & Secret Scrubbing

Mọi dịch vụ trong `smart-traffic-vn` dùng chung `src/traffic_vn/logging_utils.py` tuân thủ tuyệt đối 3 nguyên tắc của `AI-Engineer-CV-Roadmap/CONVENTIONS.md`:

1. **JSON 1 dòng ra `stdout`:** Gồm đầy đủ `ts_iso`, `level`, `service`, `cam_id`, `frame_id`, `error_code`, `msg`, `latency_ms`, `suppressed_count`, `context`.
2. **Rate-Limited Aggregation (`10s`):** Các lỗi xảy ra trong vòng lặp video (`10–30 FPS`) phải gom theo khóa `(cam_id, error_code)`, chỉ in tối đa **1 log mỗi `10s`** kèm bộ đếm `suppressed_count`.
3. **Credential Scrubbing bắt buộc:** Trước khi in log hoặc lưu báo cáo, tự động che (`***`) mọi chuỗi nhạy cảm:
   - Thông tin đăng nhập trong URL RTSP (`rtsp://user:pass@...` -> `rtsp://***:***@...`).
   - Kaggle credentials (`KAGGLE_KEY`, `KAGGLE_USERNAME`, `kaggle.json` tokens).
   - Google Drive OAuth tokens / `Authorization: Bearer ...` / API keys.

---

## 4. Operational Runbooks Đầy đủ (`CV_*` Subsystems & Observability)

### Runbook 1: `CV_INGEST_001` & `CV_INGEST_002` — RTSP Mất Kết nối / NVDEC Codec Fallback
- **Triệu chứng:** Log JSON báo `CV_INGEST_001` (RTSP timeout / corrupt video / Kaggle download error) hoặc `CV_INGEST_002` (`ffmpeg` NVDEC decode failure).
- **Nguyên nhân:** Camera RTSP rớt gói mạng TCP/UDP, hết slot NVDEC trên GPU (ví dụ >4 luồng song song), hoặc file zip Kaggle hỏng.
- **Xử lý:** Xác minh MediaMTX `:8554` bằng `rtspTransports: [tcp]`; giảm số luồng NVDEC hoặc bật fallback `ingest_kind: opencv`; kiểm tra nguồn Kaggle ZIP integrity qua `qa_gate`. Tuyệt đối không in credential RTSP/Kaggle ra log (`scrub_secrets`).

### Runbook 2: `CV_MODEL_001`, `CV_MODEL_002`, `CV_MODEL_004` & `CV_MODEL_005` — Model Load, Runtime, INT8 Gate & Nano Cap
- **Triệu chứng:** Pipeline fail-fast khi khởi động (`CV_MODEL_001` / `CV_MODEL_005`), OOM GPU/RAM (`CV_MODEL_002`), hoặc `ops/export_nano.py --target all` cảnh báo `CV_MODEL_004`.
- **Nguyên nhân:** Đường dẫn `.onnx`/`.engine`/`.xml` chưa export đúng host; model vượt trần Nano (`> 3.0M` params hoặc `> 12.5 MiB`); hoặc PTQ `INT8` làm tụt `mAP50`/`OCR EM > 1.5%`.
- **Xử lý:** Chạy `uv run python ops/export_nano.py --target trt_fp16` (và `--target trt_fp32` cho OCR nếu dùng `ocr_backend: trt_fp32`); với `CV_MODEL_002`, giảm `detector_batch_size` hoặc bật `CV_MODEL_004` fallback sang `FP16` qua `fallback_fp16_paths`.

### Runbook 3: `CV_TRACK_001` — Perspective Tracker (`C-BIoU + NSA Kalman`) Box Bất hợp lệ
- **Triệu chứng:** Cảnh báo `CV_TRACK_001` ở tần suất tối đa 1 lần/10s trong `PerspectiveCBIoUTracker`.
- **Nguyên nhân:** Đầu ra detector chứa `NaN`/`Inf` hoặc bbox đảo ngược (`x2 <= x1`, `y2 <= y1`) do driver/tensor rác.
- **Xử lý:** Tracker tự động lọc bỏ box lỗi để bảo toàn bộ lọc Kalman hiện tại. Kiểm tra bước letterbox & TensorRT/OpenVINO parity bằng `eval/verify_m6_e2e.py`.

### Runbook 4: `CV_LPR_001` & `CV_LPR_002` — 4-Corner LPD Suy biến & OCR Không đạt Regex VN
- **Triệu chứng:** Tỷ lệ `UNCONFIRMED` tăng cao dù xe đi qua Best-Zone (`CV_LPR_002`) hoặc `rectify_lpr_crop_with_lpd` hủy crop (`CV_LPR_001`).
- **Nguyên nhân:** 4 góc đa giác suy biến (diện tích nhỏ hoặc tự cắt) ở góc camera quá xiên; crop biển số mờ/thiếu sáng hoặc vượt quá trần lỗi OCR cho phép.
- **Xử lý:** Kiểm tra `configs/edge_nano_gpu.yaml` xem `ocr_backend: trt_fp32` đang bật (tránh sai số FP16 ở lớp CTC), điều chỉnh `lpr_trigger` ROI gần hơn với camera, giữ trạng thái `UNCONFIRMED` thay vì ép regex giả.

### Runbook 5: `CV_CALIB_001` — Homography Suy biến hoặc Tốc độ Ngoài ngưỡng
- **Triệu chứng:** `POST /api/v1/calibration/validate` trả HTTP `422` (`CV_CALIB_001`) hoặc cột speed xuất `null`.
- **Nguyên nhân:** 4+ điểm `correspondences` cộng tuyến, `cond(H)` quá lớn, hoặc điểm chân xe rơi ngoài `Speed ROI` vùng gần.
- **Xử lý:** Dùng tối thiểu `6` điểm `correspondences` phủ rộng mặt đường (`configs/cameras/*.yaml`) và xác thực trước qua `/api/v1/calibration/validate`.

### Runbook 6: `CV_DATA_001` — Rò rỉ Dữ liệu / Allowlist / Trùng `pHash`
- **Triệu chứng:** Dataset QA gate (`qa_gate --all`) dừng tiến trình với `CV_DATA_001`.
- **Nguyên nhân:** Video cùng `session_id` xuất hiện ở cả `train` và `val`, ảnh trùng `pHash`, hoặc nguồn Kaggle ngoài allowlist khóa cứng (`duydieunguyen/licenseplates`, `wirqhuy/vietnamese-license-plate-ocr`).
- **Xử lý:** Xóa liên kết khỏi `val`, chia tách cứng theo `session_id`, giữ `Gold-Val` cố định và chạy lại `python -m traffic_vn.data_centric.qa_gate --all --require-m2`.

### Runbook 7: `CV_REID_001` & `CV_MTMC_001` — Re-ID Collapse / Parity & Ghép sai Cross-Cam
- **Triệu chứng:** `CV_REID_001` khi tải checkpoint Re-ID hoặc `eval` phát hiện cosine collapse / mất đồng bộ gallery `dim`; `CV_MTMC_001` khi phát hiện anomaly biển số hoặc travel-time phi lý giữa 2 camera.
- **Nguyên nhân:** Chuẩn hóa BGR thay vì RGB làm trôi vector nhúng, trộn `session_id` khi train Re-ID, hoặc hai xe trùng/mờ biển số ở hai camera khác loại xe.
- **Xử lý:** Kiểm tra parity `ONNX/TRT FP16/OpenVINO` trên `eval/bench_veri776_reid.py`; đảm bảo `StreamingVectorGallery` cùng `dim=256`; chỉ merge cross-cam khi cùng `class_name` và thoả ngưỡng similarity + `Clone-Guard`.

### Runbook 8: `CV_API_001` — FastAPI `/health`, `/ready`, `/metrics` & Shutdown 503
- **Triệu chứng:** `/ready` trả HTTP `503` (hoặc `/metrics` có `traffic_vn_up 0`), WebSocket client bị ngắt (`4401`/`4403`/`1013`), hoặc MJPEG trả `401`.
- **Nguyên nhân:** SQLite WAL store bị đóng/lỗi truy vấn, tiến trình đang nhận `SIGTERM` (`shutdown_event.is_set()`), vượt `max_ws_clients`/`max_mjpeg_clients`, hoặc bật `TRAFFIC_VN_API_KEY` nhưng UI/client chưa truyền header/`api_key`.
- **Xử lý:** Probe `/health` để kiểm tra liveness process và `/ready` cho readiness; khi bật `TRAFFIC_VN_API_KEY`, nhập khóa qua nút **API Key** trên dashboard (`/`) hoặc `X-API-Key` header (`?api_key=` cho `.mjpeg`/WS). Scrape `/metrics` qua stack `docker compose --profile observability up -d`.
