# LESSONS — Nhật ký Nghiên cứu & Bài học Thực thi (`smart-traffic-vn`)

> Tài liệu append-only tuân thủ `AI-Engineer-CV-Roadmap/CONVENTIONS.md`. Tuyệt đối tách bạch **Pre-Code Research & Inherited Guardrails** (tri thức nền trước khi code) với **Post-Execution Incidents** (sự cố và kết quả thực thi thật từ `M1` trở đi).

---

## 1. Pre-Code Research & Inherited Guardrails

### `2026-12-10 [RESEARCH]` — Kế thừa ràng buộc môi trường `RTX 5060 (Blackwell sm_120)` từ Project 1
- **What:** `edge-mtmc-tracker` đã xác nhận máy đích chạy WSL2 Ubuntu với `NVIDIA GeForce RTX 5060 (sm_120, 8 GiB VRAM)`, host có Python `3.14.4` nhưng stack CUDA 12.8+ / TensorRT 10.16 / PyTorch / TrackEval chỉ ổn định trên **`Python 3.12` qua `uv`**, và Docker WSL2 dùng runtime `runc` (không hỗ trợ `--gpus all` trong container).
- **Why:** Cài trực tiếp lên Python hệ thống 3.14 hoặc cố chạy GPU trong Docker sẽ gây lỗi build wheel và thiếu CUDA runtime.
- **Guardrail cho M1+:** Luôn ghim `.venv` tại `Python 3.12` (`uv sync --python 3.12`), chạy GPU Worker native trên WSL2 và chỉ đặt hạ tầng CPU (`MediaMTX`, `FastAPI` nếu cần) trong Docker CPU.

### `2026-12-10 [RESEARCH]` — Bẫy sụt giảm độ chính xác của `INT8 PTQ` trên model nhỏ (`CV_MODEL_004`)
- **What:** Ở M4 của `edge-mtmc-tracker`, khi lượng tử hóa `YOLO11s` sang `INT8` (kể cả mixed-precision head FP32) trên `VisDrone`, `HOTA` sụt từ `28.54%` (`FP32`) xuống `11.83%`/`15.89%` và đã bị Precision Gate `CV_MODEL_004` tự động từ chối để fallback về `FP16` (`29.37%`). Với các model **Nano** (`<= 3M` tham số), độ nhạy với sai số lượng tử hóa `INT8` còn cao hơn nữa, đặc biệt ở nhánh bounding box và 4 điểm góc biển số.
- **Why:** Dynamic range của feature map trên mạng Nano hẹp và ít kênh dư thừa để bù sai số calibration.
- **Guardrail cho M3–M5:** Trên GPU dùng `FP16` làm chuẩn mặc định; mọi thử nghiệm `INT8` (TensorRT hoặc OpenVINO) **bắt buộc** phải đi qua Precision Gate (`ΔmAP50 <= 1.5%`, `ΔOCR Exact Match <= 1.5%`, giữ nguyên lớp đầu/cuối nếu cần `QAT` hoặc `INT8-mixed`) trước khi chấp nhận deploy.

### `2026-12-10 [RESEARCH]` — Biển số 2 dòng Việt Nam (`LpV`) và sai lầm phổ biến khi chỉ dùng Axis-Aligned Crop + OCR 1 dòng
- **What:** Dataset Kaggle `duydieunguyen/licenseplates` chứa cả `LpD` (1 dòng, ~3,510 ảnh) và `LpV` (2 dòng, ~1,625 ảnh) gắn nhãn **4 điểm góc Polygon**. Biển xe máy và nhiều biển ô tô tại VN là biển 2 dòng và thường bị nghiêng mạnh ở góc camera giao thông xiên.
- **Why:** Nếu chỉ detect box hình chữ nhật đứng rồi đưa thẳng vào OCR CTC 1 dòng, ký tự hàng trên và hàng dưới đè lên nhau hoặc bị cắt xéo khiến tỉ lệ nhận nhầm ký tự tăng vọt.
- **Guardrail cho M3:** Bắt buộc dùng **4-Corner Detection** + **Perspective Rectification (Homography 4 điểm)** để nắn phẳng biển số; riêng lớp `LpV` tách/ghép 2 nửa trên-dưới theo tỷ lệ an toàn (hoặc head OCR chuyên 2 dòng) trước khi đưa vào Temporal Voting + kiểm tra Regex biển số VN.

### `2026-12-10 [RESEARCH]` — Nhiễu khuếch đại vùng xa trong đo tốc độ bằng Homography
- **What:** Khi ánh xạ tọa độ pixel điểm chân xe $(u, v)$ qua ma trận Homography $H$ ra mặt phẳng đường $(X, Y)$ mét, sai số detector chỉ $\pm 2\text{ px}$ ở vùng xa (gần đường chân trời) tương ứng với sai số nhiều mét ngoài thực tế, làm vận tốc tức thời nhảy vọt (`150–300 km/h` giả).
- **Why:** Phép biến đổi phối cảnh nén hàng trăm mét vào vài chục pixel ở phần trên ảnh.
- **Guardrail cho M4:** Chỉ tính vận tốc khi xe nằm trong **Calibration ROI tin cậy** (vùng có mật độ pixel/mét đủ cao), tính trên **cửa sổ trượt (sliding window $\Delta t \ge 0.4\text{s}$)** bằng `median` tốc độ, và lọc ngưỡng vật lý trước khi phát cảnh báo vượt tốc độ.

### `2026-12-10 [RESEARCH]` — Chiến lược tải chọn lọc Google Drive (`28.8 GB`) & Chống rò rỉ dữ liệu theo Session
- **What:** Hai thư mục Drive `VID_2107` (`14.3 GB`) và `VID_1908` (`14.5 GB`) có tổng dung lượng ~28.8 GB với các video dài độ phân giải HD/4K. Nếu cắt frame ngẫu nhiên từ cùng một video để chia Train/Val, mô hình Nano sẽ học thuộc nền đường và cùng một đoàn xe (frame leakage -> mAP ảo).
- **Why:** Video giao thông liên tiếp có độ tương đồng cực cao giữa frame $t$ và frame $t+10$.
- **Guardrail cho M1–M2:** Bắt buộc chia `train / val / test` theo **file video / khoảng thời gian liên tục có vùng đệm bỏ trống (session-boundary split)**; ở M1 chỉ tải trước `HD_1.920 x 1.080_IMG_0578.MOV` (`1.1 GB`) và trích clip ngắn theo đoạn thay vì kéo mù quáng cả `28.8 GB`.

### `2026-12-10 [RESEARCH]` — Kỷ luật bản quyền cho mô hình Edge & Kaggle Datasets
- **What:** `YOLO11n` dùng giấy phép `AGPL-3.0`, dataset Kaggle `duydieunguyen/licenseplates` ghi license `Unknown`, còn `wirqhuy/vietnamese-license-plate-ocr` ghi `MIT`.
- **Why:** Trộn code GPL/AGPL trực tiếp vào logic pipeline hoặc dùng dataset `Unknown` license cho trọng số thương mại sẽ vi phạm tuân thủ bản quyền.
- **Guardrail:** Tách mọi detector sau giao diện `BaseDetector` (`ONNX/TRT`), giữ phần logic tracking/LPR/analytics sạch bản quyền (`MIT/Apache-2.0`), ghi rõ nguồn gốc & phạm vi `benchmark/research-only` trong Dataset Registry khi license nguồn chưa phải `MIT/Apache-2.0/CC-BY`.

---

## 2. Post-Execution Incidents

### `2026-12-10 [WARNING]` — Google Drive `403 RATE_LIMIT_EXCEEDED` khi tải liên tiếp file dung lượng lớn
- **What:** Khi `fetch_datasets` tải xong `IMG_0578.MOV` (`1.1 GB`) và chuyển ngay sang `IMG_0577.MOV` (`2.0 GB`), Google Drive API trả `403: Quota exceeded ... Requests per minute (reason=RATE_LIMIT_EXCEEDED)`.
- **Why:** Tải liên tiếp nhiều tệp GB trong cùng cửa sổ 1 phút chạm ngưỡng quota truy vấn/phút của project Drive CLI.
- **Next time / Fix:** Đợi qua cửa sổ `60–65s` rồi chạy lại (`download_drive_file` bỏ qua file đã tải hoàn chỉnh nên resume sạch); ở M2 nên thêm retry backoff có jitter (`~65s`) cho mã `RATE_LIMIT_EXCEEDED` khi kéo nhiều file `VID_2107`.

### `2026-12-10 [WARNING]` — Cấu trúc `lp_ocr_dataset_vi/labels/*.txt`, ký tự `Đ` (`MĐ`) và xung đột nhãn thật trong Kaggle LPR
- **What:** Lần chạy chuẩn bị LPR đầu tiên cho `vn_regex_valid_rate = 0.0` vì `labels/train.txt` tham chiếu đường dẫn tương đối `imgs/train/...` tính từ thư mục cha (`lp_ocr_dataset_vi/`) chứ không phải `labels/` hay `raw_dir`. Ngoài ra bộ dữ liệu thật chứa biển xe máy điện `60MĐ1 01657` (ký tự `Đ`) và `2` cặp ảnh trùng SHA-256 nhưng khác nhãn (`30A31588` vs `30A34588`; `30G31553` vs `80G31553`).
- **Why:** Hàm chuẩn hóa cũ strip ký tự ngoài `[A-Z0-9]` (mất `Đ`) và chưa kiểm tra `ann_file.parent.parent / rel_img`.
- **Next time / Fix:** Đã cập nhật `lpr_prepare.py` hỗ trợ `ann_file.parent.parent`, giữ `Đ` trong alphabet & regex `MĐ`, thêm regression test `test_prepare_lpr_supports_nested_labels_txt_layout`, nâng `vn_regex_valid_rate` lên `98.24%` và cách ly `4` mẫu xung đột nhãn.

### `2026-12-10 [SUCCESS]` — Hiệu chỉnh ngưỡng kích thước ONNX FP32 cho All-Nano (`10.24 MiB` vs `10.0 MiB`)
- **What:** Xuất `YOLO11n` (`2,616,248` fused params, `<= 3.0M` cap) sang ONNX `FP32` (`imgsz=640, opset=17, onnxslim 0.1.99`) tạo file `10,741,397 bytes` (`10.24 MiB`), kích hoạt `CV_MODEL_005` ở ngưỡng giả định `10.0 MiB`.
- **Why:** Riêng trọng số `FP32` của `2.62M` tham số đã chiếm `9.98 MiB` (`2,616,248 × 4` bytes), cộng thêm hằng số anchor/stride `8400` và metadata đồ thị ONNX (~`276 KB`) tất yếu vượt `10.0 MiB`; với trần `3.0M` params, trọng số `FP32` tối đa là `11.44 MiB`.
- **Next time / Fix:** Giữ nguyên trần cứng `3,000,000` params và hiệu chỉnh `NANO_ONNX_MAX_MB` cho **`FP32` ONNX** thành `12.5 MiB` trong `budget.py`, `docs/05`, `M1 Spec`, và `test_detectors_and_parity.py`. (Các file `FP16` ONNX / TensorRT ở M5 chỉ ~`5.4 MiB`.)
