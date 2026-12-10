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

## 4. Runbooks Vận hành Sơ bộ (M0 Baseline — Sẽ bổ sung sau M1–M5)

### Runbook 1: `CV_MODEL_004` — Precision Gate từ chối model `INT8`
- **Triệu chứng:** Quá trình `ops/export_nano.py --precision int8` báo `CV_MODEL_004`, `mAP50` hoặc `OCR Exact Match` tụt vượt ngưỡng `1.5%`.
- **Nguyên nhân:** Dải động của mạng Nano bị nén quá mức ở nhánh regression 4 góc biển số hoặc đầu box detection.
- **Xử lý:** Chuyển profile về `FP16` (GPU) hoặc giữ lớp đầu/cuối (`head` / `lm_head`) ở `FP32/FP16` (mixed-precision) và chọn bộ ảnh calibration đa dạng ánh sáng từ `VID_2107`/`VID_1908`.

### Runbook 2: `CV_DATA_001` — Rò rỉ dữ liệu giữa Train và Validation
- **Triệu chứng:** Dataset QA gate từ chối tạo split.
- **Nguyên nhân:** Cùng một video gốc (ví dụ `20260721_101121.mp4`) bị cắt clip đưa vào cả `train` và `val`, hoặc hai bộ dataset Kaggle crawl về chứa ảnh trùng `pHash`.
- **Xử lý:** Xóa liên kết khỏi `val`, chỉ chia tách theo `session_id` và chạy lại bước khử trùng lặp `pHash`.
