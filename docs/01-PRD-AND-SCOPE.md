# 01 — Product Requirements Document (PRD) & Scope (`smart-traffic-vn`)

> **Trạng thái:** `M0 Complete — Architecture, PRD, Dataset Inventory & ADRs (M1 Pending)`  
> **Mục tiêu cốt lõi:** Xây dựng hệ thống phân tích giao thông đường phố Việt Nam (**All-Nano Edge Cascade** kết hợp **Data-Centric Active Learning**, **Perspective-Aware Tracking**, **4-Corner LPR Temporal Voting** và **Homography Speed Estimation**) chạy nhẹ, nhanh, chính xác trên phần cứng Edge (tối ưu cho cả **Edge GPU** lẫn **CPU / NPU**).

---

## 1. Bối cảnh & 4 nút thắt đặc thù của Giao thông Việt Nam

Ở Project 1 (`edge-mtmc-tracker`), bài toán trọng tâm là ghép hành trình xuyên nhiều camera (**MTMC**) cho xe cộ/người ở môi trường chuẩn hóa (`VisDrone`, `Synthehicle`). Khi đưa ra **đường phố Việt Nam thực tế** (như các luồng video quay thực địa trong `VID_2107` và `VID_1908`), hệ thống gặp **4 nút thắt mới hoàn toàn**:

1. **Mật độ xe máy cực dày & góc camera xiên (`10–15 FPS` thực địa):**
   Xe máy chiếm đa số, đi sát nhau, che khuất liên tục và thay đổi kích thước rất nhanh giữa tiền cảnh (gần ống kính) và hậu cảnh (xa). Model detect đại trà trên COCO dễ gộp nhiều xe máy thành một box hoặc rớt nhãn khi xe đi thành cụm; đồng thời tracker IoU cố định dễ vỡ track khi camera tụt FPS.
2. **Biển số Việt Nam vừa có 1 dòng (`LpD`) vừa có 2 dòng (`LpV`), nghiêng và nhòe chuyển động:**
   Khác với biển số 1 dòng phẳng ở phương Tây, xe máy và nhiều ô tô tại Việt Nam dùng biển 2 dòng góc nghiêng mạnh. Đọc OCR trên từng frame rời rạc bằng crop hình chữ nhật đứng gây nhầm ký tự cao (`0/D/O`, `8/B`, `5/S`, `4/A`).
3. **Đo tốc độ & đếm lưu lượng dễ sai lệch vì phối cảnh:**
   Đo tốc độ bằng khoảng cách pixel trực tiếp sẽ sai hoàn toàn khi xe di chuyển dọc trục camera; còn ánh xạ qua ma trận Homography lại khuếch đại sai số pixel ở vùng xa thành vận tốc ảo (`> 150 km/h`).
4. **Domain Gap & thiếu nhãn GT trực tiếp trên video đường phố Việt Nam:**
   Video camera đường phố thực tế không có sẵn bounding box hay track GT như `VisDrone`/`Synthehicle`. Nếu không có quy trình **Data-Centric Active Learning** và bộ **Proxy Metrics** minh bạch, kỹ sư CV không thể biết model fine-tune có thực sự tốt hơn hay chỉ overfit.

---

## 2. Đối tượng sử dụng (User Personas)

| Persona | Nhu cầu cốt lõi | Cách tương tác với hệ thống |
|---|---|---|
| **Traffic / ITS Operator** | Xem trực tiếp lưu lượng xe theo loại (`xe máy`, `ô tô`, `xe buýt`, `xe tải`), tốc độ ước lượng, biển số đã xác nhận và các cảnh báo vi phạm ít báo giả | Dashboard **FastAPI Web UI** (live stream + HUD overlay + bảng biển số & vi phạm) hoặc **Rerun `.rrd` Replay** |
| **Data-Centric CV Engineer** | Tự động trích xuất ca khó (*hard negatives*, *LPR disagreement*, *track breaks*) từ video thực tế (`VID_2107`, `VID_1908`), quản lý phiên bản dataset chống rò rỉ và chạy ablation trước/sau fine-tune | Pipeline `traffic_vn.data_centric`, Dataset Registry YAML, báo cáo **Proxy Metrics** & `TrackEval` |
| **Edge / Embedded Deployment Engineer** | Chạy toàn bộ chuỗi AI trên một máy Edge nhỏ gọn với toàn bộ model dạng **Nano (`<= 3M` params/stage)**, linh hoạt chuyển đổi giữa **Edge GPU (`TensorRT FP16`)** và **Edge CPU/NPU (`ONNX Runtime / OpenVINO`)** mà không tụt FPS về mức vô dụng | Cấu hình Runtime YAML (`Profile A GPU` vs `Profile B CPU/NPU`), `Adaptive Detect Stride`, `Lazy LPR Gate`, telemetry FPS/Latency/RAM |

---

## 3. Goals, Non-Goals & Anti-Goals

### Goals (Phải đạt)
- **G1 — All-Nano Edge-First Constraint:** Toàn bộ 3 model AI trên đường nóng (**Vehicle Detector**, **4-Corner LPD**, **LPR OCR**) đều sử dụng kiến trúc **Nano (`<= 3M` tham số mỗi model, dung lượng ONNX `< 10 MB`/model)** để tối ưu tốc độ và tiêu thụ VRAM/RAM cực thấp trên Edge GPU, CPU và NPU.
- **G2 — Data-Centric Vehicle Detector Fine-Tuning:** Khai thác trực tiếp dữ liệu video giao thông VN thực tế (`VID_2107`, `VID_1908`) qua vòng lặp **Offline Teacher-Student Pseudo-Labeling & Active Learning** (loại trừ các bộ Kaggle phương tiện bên thứ 3 kém chất lượng), cải thiện định lượng khả năng phát hiện xe máy/ô tô trên tập Validation Việt Nam không trùng session so với Baseline Zero-Shot.
- **G3 — Perspective-Aware Single-Camera Tracking:** Mở rộng `C-BIoU + NSA Kalman` với cơ chế co giãn vùng tìm kiếm theo tọa độ dọc $y$ trên ảnh (phối cảnh) và hỗ trợ chạy khi **Detector chạy thưa (`Adaptive Detect Stride`)** trên CPU/NPU.
- **G4 — 4-Corner LPD (`LpD` / `LpV`) + LPR Temporal Voting:** Huấn luyện Nano 4-Corner LPD trên `duydieunguyen/licenseplates` và Nano LPR OCR trên `wirqhuy/vietnamese-license-plate-ocr`; kết hợp **Perspective Warp**, tách biển 2 dòng, **Temporal Voting** có trọng số chất lượng và kiểm tra **VN Plate Regex** nhằm tăng vọt độ chính xác so với đọc 1 frame rời rạc.
- **G5 — Homography Calibration & Noise-Robust Analytics:** Ánh xạ mặt đường thực tế, lọc nhiễu vùng xa (Calibration ROI + sliding median), đếm lưu lượng hai chiều theo lớp xe và phát hiện vi phạm (sai làn, đi ngược chiều, vượt tốc độ, dừng đỗ trái phép) kèm Anti-False-Alarm FSM.
- **G6 — Dual Hardware Runtime (`GPU TRT` + `CPU/NPU ONNX/OpenVINO`):** Chứng minh hệ thống chạy thực tế mượt mà trên `RTX 5060` (`TensorRT FP16`) **và** có profile cấu hình rõ ràng chạy được trên `CPU/NPU` thông qua `ONNX Runtime`/`OpenVINO` + `Adaptive Stride` + `Motion Gate` + `Lazy LPR`.

### Non-Goals (Không làm trong Project 2)
- **Không xây lại Multi-Camera MTMC:** Bài toán ghép Global ID xuyên nhiều camera và `$0` Cloud Control Plane đã hoàn thiện trong **Project 1 (`edge-mtmc-tracker`)**. `smart-traffic-vn` tập trung vào **Single-Camera Deep Traffic Analytics & LPR** (và có thể xuất event chuẩn nếu tích hợp vào `edge-mtmc-tracker` sau này).
- **Không nhận diện khuôn mặt / sinh trắc học:** Không lưu trữ hay nhận diện khuôn mặt người điều khiển xe máy để đảm bảo Privacy-by-Design.
- **Không xây Monolith VMS:** Dùng `MediaMTX` hoặc nguồn file/RTSP chuẩn thay vì viết lại media server ([ADR-004](./adr/ADR-004-license-boundary-and-standalone-repo.md)).
- **Không đưa model nặng (`Medium`, `Large`, `XLarge`, VLM > 1B) lên đường nóng Edge:** Những model nặng (nếu có) chỉ dùng ngoại tuyến ở công cụ hỗ trợ gắn nhãn (*Semi-Auto Labeling Teacher*).

### Anti-Goals (Tuyệt đối tránh)
- **Không điền sẵn số liệu ước lượng vào `STATUS.md`.**
- **Không để rò rỉ khung hình (`frame leakage`):** Tuyệt đối không chia ngẫu nhiên các frame trong cùng một đoạn video `VID_2107`/`VID_1908` vào cả `train` và `val/test`.
- **Không chạy LPD + OCR ở mọi khung hình cho mọi xe:** Phải đi qua **Lazy Best-Zone LPR Trigger** để giữ thông lượng Edge cao.
- **Không gắn chặt logic nghiệp vụ vào thư viện `AGPL-3.0`:** Mọi detector phải nằm sau lớp trừu tượng `BaseDetector` (`ONNX/TRT`).

---

## 4. Chỉ tiêu nghiệm thu định lượng (Acceptance KPIs — Mục tiêu thiết kế)

> *Đây là **ngưỡng mục tiêu (Target Gate)** để đánh giá ở các mốc `M1–M6`; mọi giá trị đo thực tế sau khi chạy sẽ được ghi vào [STATUS.md](../STATUS.md).*

| Hạng mục | Chỉ số đo | Ngưỡng mục tiêu (`M1–M6`) | Phương pháp kiểm chứng |
|---|---|---|---|
| **Kích thước All-Nano** | Tham số & dung lượng mỗi model | `<= 3.0M` params/model; `< 10 MB` ONNX (`FP32`) / `< 5 MB` (`FP16`/`INT8`) | Script kiểm tra ONNX metadata & profiler |
| **Vehicle Det (VN Val)** | `Δ mAP50` (đặc biệt lớp `motorbike`) | Tăng rõ rệt (`>= +8% mAP50` trên VN Hard Val) so với `YOLO11n` Zero-Shot | Đánh giá trên tập VN Val tách theo session |
| **Perspective Tracking** | `IDSW` & `VN Proxy Frag Rate` | Giảm `IDSW` ở 10–15 FPS so với `ByteTrack`; giảm `Track Fragmentation Rate` trên `VID_*` | `TrackEval` trên `VisDrone` + Proxy script trên `VID_1908`/`VID_2107` |
| **4-Corner LPD (`LpD`/`LpV`)** | `mAP50` & sai số góc | `mAP50 >= 0.90` trên split 70/30 của `duydieunguyen/licenseplates`; góc 4 điểm ổn định | Eval trên `LpD` và `LpV` riêng biệt |
| **LPR Temporal Voting** | `Exact Match` & `VN-Regex Valid Rate` | Voting đa khung hình vượt Single-Frame (`>= +10%` Exact Match trên video mờ/nghiêng; `Valid Regex >= 85%` trên track đủ mẫu) | Ablation Single-Frame Axis-Crop vs 4-Corner Warp vs Temporal Voting |
| **Lazy LPR Savings** | Tỷ lệ giảm số lần gọi LPD+OCR | Giảm `>= 75%` số lần gọi LPD+OCR so với *Every-frame LPR* | Đếm trực tiếp số forward pass / track |
| **Edge Speed (GPU & CPU)** | FPS & Độ trễ | **GPU (`RTX 5060`):** `>= 60 FPS` (1 luồng) / `>= 25 FPS/luồng` đa luồng; **CPU (`i7-10700`):** `>= 12–15 FPS` thực tế nhờ Adaptive Stride (`detect @ 5–10 FPS`) | Benchmark script `eval/bench_edge_profiles.py` |

---

## 5. Lộ trình Milestone (`M0–M6`)

- **M0 (Done):** Khởi tạo repo độc lập `smart-traffic-vn`, chốt kiến trúc **All-Nano Edge**, kiểm kê Drive `VID_2107`/`VID_1908` & Kaggle `LPD`/`LPR`, viết `README`, `STATUS`, `LESSONS`, `docs/01..05` và `ADR-001..004`.
- **M1 (Tuần 1–2 — Spec Ready):** Setup `uv` Python 3.12 (`RTX 5060 sm_120`), tải chọn lọc clip mẫu từ `VID_1908`, tải & QA **2 bộ Kaggle đã khóa** (`duydieunguyen/licenseplates` + `wirqhuy/vietnamese-license-plate-ocr`, **không trộn dataset xe Kaggle bên thứ 3 kém chất lượng**); dựng `BaseDetector`, `BaselineByteTrack`, pipeline baseline `YOLO11n` zero-shot, bộ **Proxy Metrics** & `VisDrone B0`.
- **M2 (Tuần 3–4):** Xây vòng lặp **Data-Centric Active Learning** (lọc frame khó + semi-auto labeling + kiểm tra zero session leakage), fine-tune Nano Vehicle Detector (`YOLO11n` + `DEIMv2-Nano`/`RT-DETR` swap), cài đặt **Perspective-Aware `C-BIoU + NSA Kalman`** & benchmark ở 10–15 FPS.
- **M3 (Tuần 5–6):** Huấn luyện & xuất ONNX **Nano 4-Corner LPD (`LpD`/`LpV`)** + thuật toán **Perspective Warp & 2-Line Split** + huấn luyện/tối ưu **Nano LPR OCR** + **Temporal Voting & VN Regex Grammar**; chạy ablation chứng minh độ vượt trội.
- **M4 (Tuần 7):** Hiệu chuẩn **Homography**, thuật toán đo tốc độ chống nhiễu vùng xa, đếm xe hai chiều theo phân loại & bộ luật vi phạm giao thông VN + Anti-FA FSM.
- **M5 (Tuần 8–9):** Đóng gói tối ưu Edge 2 cấu hình (**GPU TensorRT FP16/INT8 gated** & **CPU/NPU ONNX/OpenVINO + Adaptive Stride + Motion Gate**), `MediaMTX` RTSP ingest, FastAPI REST/WS Live Dashboard & xuất replay `Rerun.io` `.rrd`.
- **M6 (Tuần 10):** Chạy kiểm thử toàn trình E2E trên video thực tế `VID_2107`/`VID_1908`, Post-Mortem Audit, cập nhật `AI-Engineer-CV-Roadmap` và chuẩn bị trích xuất **Shared Phase `cv-edge-sdk`** (tổng hợp module dùng chung từ Project 1 + Project 2).
