# STATUS — Trạng thái Triển khai & Benchmark Ledger (`smart-traffic-vn`)

> **Quy tắc bất biến:** Mọi ô trong **Benchmark Ledger** dưới đây **tuyệt đối không được điền số ước lượng**. Mọi kết quả chỉ được cập nhật sau khi chạy script benchmark thực tế kèm **Git SHA**, **Dataset Split**, **Hardware Profile** và đường dẫn artifact JSON/Log tái lập.

---

## 1. Trạng thái Milestone (`M0–M6`)

| Milestone | Phạm vi chính | Trạng thái | Điều kiện hoàn thành (Exit Gate) |
|---|---|---|---|
| **M0** | Khởi tạo repo độc lập `smart-traffic-vn`, PRD, Kiến trúc All-Nano, Kiểm kê Drive (`VID_2107`/`VID_1908`) & Kaggle (`LPD`/`LPR`), Thuật toán, Quy chuẩn lỗi & 4 ADRs | **Done** | Đầy đủ `README`, `STATUS`, `LESSONS`, `docs/01..05`, `docs/adr/ADR-001..004`, liên kết sạch, commit trên `main` |
| **M1** | Dựng Layer 6+2 (`./ops/verify.sh` + CI + `ruff TID251` + `mypy --strict`), `uv` `3.12` (`RTX 5060 sm_120`), tải chọn lọc `IMG_0578.MOV` & `IMG_0577.MOV`, tải & QA **chỉ 2 bộ Kaggle** (`duydieunguyen/licenseplates`, `wirqhuy/vietnamese-license-plate-ocr`), `BaseDetector` + `BaselineByteTrack` + `YOLO11n` Zero-Shot + Proxy Metrics + `VisDrone B0` *(Spec Ready — 7-Layer Guardrails)* | **Spec Ready** | `./ops/verify.sh` PASS (`ruff` + `TID251` + `mypy --strict` + `pytest`/`hypothesis`), CI xanh, `Dataset QA` sạch `CV_DATA_001`, ghi nhận `M1_vn_proxy_baseline.json` & `M1_visdrone_b0.json` thật |
| **M2** | Data-Centric Fine-Tuning cho **Nano Vehicle Detector** (`YOLO11n` + kiểm chứng contract `DEIMv2-Nano`/`RT-DETR`), Active Learning Hard-Negative Mining, **Perspective-Aware `C-BIoU + NSA Kalman`** | **Planned** | Cải thiện định lượng trên VN Val split + `VisDrone2019-MOT-val` (`TrackEval`), `zero session leakage` |
| **M3** | **4-Corner Nano LPD** (`LpD`/`LpV` từ `duydieunguyen/licenseplates`) + Perspective Warp + **Nano LPR OCR** (`wirqhuy/vietnamese-license-plate-ocr`) + **Temporal Voting & VN Plate Regex** | **Planned** | Ablation chứng minh Temporal Voting + 4-Corner Warp vượt Single-Frame Axis-Crop về Exact Match & Valid-Regex Rate |
| **M4** | Hiệu chuẩn **Homography**, đo tốc độ đa khung hình (lọc nhiễu vùng xa), đếm lưu lượng theo loại xe & phát hiện vi phạm (ngược chiều/sai làn/dừng sai) kèm Anti-FA FSM | **Planned** | Speed sanity/MAE đạt ngưỡng mục tiêu, unit tests + replay kiểm chứng ổn định |
| **M5** | Tối ưu Edge: **GPU Profile** (`FFmpeg NVDEC + TRT 10.16 FP16` & `INT8` gated) + **CPU/NPU Profile** (`ONNX Runtime / OpenVINO` + Adaptive Detect Stride + Motion Gate) + `MediaMTX` + FastAPI UI + `Rerun .rrd` | **Planned** | Vượt ngưỡng FPS/Latency/RAM trên cả Profile GPU và Profile CPU, soak test ổn định |
| **M6** | Kiểm thử E2E toàn diện trên clip thực tế `VID_2107` / `VID_1908`, Post-Mortem Audit, chốt danh sách module trích xuất sang **`cv-edge-sdk`** (Shared Phase sau Project 2) | **Planned** | Unit + Integration tests PASS, demo end-to-end tái lập được |

---

## 2. Benchmark Ledger (Chỉ điền số đo thật sau khi chạy)

### 2.1. Vehicle Detector Nano (Baseline Zero-Shot vs Data-Centric Fine-Tuned)

| Model & Biến thể | Số tham số | Kích thước ONNX | Dataset / Split | mAP50 (All) | mAP50 (`motorbike`) | mAP50-95 | VN Proxy Det Stability | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|---|
| `YOLO11n` Zero-Shot (Baseline `B0`) | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `VN Val + VisDrone` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M1` |
| `YOLO11n` Data-Centric FT (`E1`) | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `VN Val` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M2` |
| `DEIMv2-Nano / RT-DETR Nano` (`Apache-2.0`) | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `VN Val` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M2` |

### 2.2. Perspective-Aware Single-Camera Tracking (`VisDrone` + VN Traffic Proxy)

| Cấu hình Tracker | FPS giả lập | HOTA (`VisDrone`) | IDF1 (`VisDrone`) | IDSW (`VisDrone`) | VN Proxy Frag Rate (/1k) | Short-Track Ghost Ratio (M1+) | LPR Flip Rate (M3+) | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|---|
| Standard `ByteTrack` Baseline | `Native + 10–15 FPS` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `N/A (M3)` | `Pending M1` |
| `C-BIoU + NSA Kalman` (from P1) | `Native + 10–15 FPS` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M2` |
| **Perspective-Aware `C-BIoU + NSA`** | `Native + 10–15 FPS` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M2` |

### 2.3. 4-Corner Nano LPD (`duydieunguyen/licenseplates` — 70/30 Val Split)

| Model LPD Nano | Tham số / Size | `mAP50` (`LpD` 1 dòng) | `mAP50` (`LpV` 2 dòng) | Corner Error (px norm) | Latency (ms) | Git SHA / Artifact |
|---|---|---|---|---|---|---|
| `YOLO11n` Box-Only Baseline | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `N/A` | `TBD — Chưa đo thực tế` | `Pending M3` |
| `YOLO11n-pose` (4-Corner Polygon) | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M3` |

### 2.4. Nano LPR OCR & Temporal Voting (`wirqhuy/vietnamese-license-plate-ocr` + `VID_*` Tracks)

| Cấu hình LPR | Single-Frame Exact Match | Single-Frame CER | Temporal Voting Exact / Consensus | VN-Regex Valid Rate | Lazy LPR Call Reduction | Git SHA / Artifact |
|---|---|---|---|---|---|---|
| Axis-Crop + Nano OCR (Single Frame) | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `N/A` | `TBD — Chưa đo thực tế` | `0%` | `Pending M3` |
| 4-Corner Warp + Nano OCR (Single Frame) | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `N/A` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M3` |
| **4-Corner Warp + Lazy Gate + Temporal Voting** | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M3` |

### 2.5. Ma trận Hiệu năng Edge (GPU vs CPU/NPU)

| Profile & Runtime | Phần cứng đo | Model Stack | Effective FPS | E2E Latency P95 | Peak VRAM / RAM | Tổng dung lượng Engine/ONNX | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|
| **Profile A (GPU)**: `NVDEC + TRT 10.16 FP16` | `RTX 5060 8 GiB` | Full All-Nano Cascade | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M5` |
| **Profile A-INT8**: `TRT INT8` (Precision Gated) | `RTX 5060 8 GiB` | Full All-Nano Cascade | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M5` |
| **Profile B (CPU/NPU)**: `ONNX Runtime / OpenVINO` + Adaptive Stride | `i7-10700` CPU | Full All-Nano Cascade | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M5` |
