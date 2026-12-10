# STATUS — Trạng thái Triển khai & Benchmark Ledger (`smart-traffic-vn`)

> **Quy tắc bất biến:** Mọi ô trong **Benchmark Ledger** dưới đây **tuyệt đối không được điền số ước lượng**. Mọi kết quả chỉ được cập nhật sau khi chạy script benchmark thực tế kèm **Git SHA**, **Dataset Split**, **Hardware Profile** và đường dẫn artifact JSON/Log tái lập.

---

## 1. Trạng thái Milestone (`M0–M6`)

| Milestone | Phạm vi chính | Trạng thái | Điều kiện hoàn thành (Exit Gate) |
|---|---|---|---|
| **M0** | Khởi tạo repo độc lập `smart-traffic-vn`, PRD, Kiến trúc All-Nano, Kiểm kê Drive (`VID_2107`/`VID_1908`) & Kaggle (`LPD`/`LPR`), Thuật toán, Quy chuẩn lỗi & 4 ADRs | **Done** | Đầy đủ `README`, `STATUS`, `LESSONS`, `docs/01..05`, `docs/adr/ADR-001..004`, liên kết sạch, commit trên `main` |
| **M1** | Dựng Layer 6+2 (`./ops/verify.sh` + CI + `ruff TID251` + `mypy --strict`), `uv` `3.12` (`RTX 5060 sm_120`), tải chọn lọc `IMG_0578.MOV` & `IMG_0577.MOV`, tải & QA **chỉ 2 bộ Kaggle** (`duydieunguyen/licenseplates`, `wirqhuy/vietnamese-license-plate-ocr`), `BaseDetector` + `BaselineByteTrack` + `YOLO11n` Zero-Shot + Proxy Metrics + `VisDrone B0` | **Done** | `./ops/verify.sh` PASS (`33 passed` in `1.18s`), `qa_gate --all` PASS, 4-gate ONNX parity PASS (`CPU` & `CUDA`), ghi nhận `M1_vn_proxy_baseline.json`, `M1_visdrone_b0.json` & `M1_onnx_parity.json` thật, `test_m1_smoke.py` PASS |
| **M2** | Data-Centric Fine-Tuning cho **Nano Vehicle Detector** (`YOLO11n` + kiểm chứng contract `DEIMv2-Nano`/`RT-DETR`), Active Learning Hard-Negative Mining, **Perspective-Aware `C-BIoU + NSA Kalman`** *(Spec Ready — 7-Layer Guardrails)* | **Spec Ready** | Cải thiện định lượng trên VN Val split + `VisDrone2019-MOT-val` (`TrackEval`), `zero session leakage`, PASS 4-gate ONNX parity |
| **M3** | **4-Corner Nano LPD** (`LpD`/`LpV` từ `duydieunguyen/licenseplates`) + Perspective Warp + **Nano LPR OCR** (`wirqhuy/vietnamese-license-plate-ocr`) + **Temporal Voting & VN Plate Regex** | **Planned** | Ablation chứng minh Temporal Voting + 4-Corner Warp vượt Single-Frame Axis-Crop về Exact Match & Valid-Regex Rate |
| **M4** | Hiệu chuẩn **Homography**, đo tốc độ đa khung hình (lọc nhiễu vùng xa), đếm lưu lượng theo loại xe & phát hiện vi phạm (ngược chiều/sai làn/dừng sai) kèm Anti-FA FSM | **Planned** | Speed sanity/MAE đạt ngưỡng mục tiêu, unit tests + replay kiểm chứng ổn định |
| **M5** | Tối ưu Edge: **GPU Profile** (`FFmpeg NVDEC + TRT 10.16 FP16` & `INT8` gated) + **CPU/NPU Profile** (`ONNX Runtime / OpenVINO` + Adaptive Detect Stride + Motion Gate) + `MediaMTX` + FastAPI UI + `Rerun .rrd` | **Planned** | Vượt ngưỡng FPS/Latency/RAM trên cả Profile GPU và Profile CPU, soak test ổn định |
| **M6** | Kiểm thử E2E toàn diện trên clip thực tế `VID_2107` / `VID_1908`, Post-Mortem Audit, chốt danh sách module trích xuất sang **`cv-edge-sdk`** (Shared Phase sau Project 2) | **Planned** | Unit + Integration tests PASS, demo end-to-end tái lập được |

---

## 2. Benchmark Ledger (Chỉ điền số đo thật sau khi chạy)

### 2.1. Vehicle Detector Nano (Baseline Zero-Shot vs Data-Centric Fine-Tuned)

| Model & Biến thể | Số tham số | Kích thước ONNX | Dataset / Split | mAP50 (All) | mAP50 (`motorbike`) | mAP50-95 | VN Proxy Det Stability | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|---|
| `YOLO11n` Zero-Shot (Baseline `B0`) | `2,624,080` (`PyTorch`) / `2,658,290` (`ONNX` w/ consts) | `10.24 MiB` (`FP32`) | `VID_1908` (`IMG_0578`/`0577`) + `VisDrone` | `Pending M2 (DetA=10.08% VisDrone)` | `Pending M2` | `Pending M2` | `low_conf_ratio=65.36%` (`0578`) / `81.13%` (`0577`); `44.90–56.03 FPS` (GPU native) / `27.03–27.95 FPS` (ONNX CPU 10fps); `511.1 MiB` VRAM | `00263e3` · [M1_vn_proxy_baseline.json](./eval/results/M1_vn_proxy_baseline.json) |
| `YOLO11n` Data-Centric FT (`E1`) | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `VN Val` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M2` |
| `DEIMv2-Nano / RT-DETR Nano` (`Apache-2.0`) | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `VN Val` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `TBD — Chưa đo thực tế` | `Pending M2` |

### 2.2. Perspective-Aware Single-Camera Tracking (`VisDrone` + VN Traffic Proxy)

| Cấu hình Tracker | FPS giả lập | HOTA (`VisDrone`) | IDF1 (`VisDrone`) | IDSW (`VisDrone`) | VN Proxy Frag Rate (/1k) | Short-Track Ghost Ratio (M1+) | LPR Flip Rate (M3+) | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|---|
| Standard `ByteTrack` Baseline | `Native 30 FPS / Sim 10 FPS` | `22.56%` (`30 FPS`) / `18.20%` (`10 FPS`) | `20.06%` (`30 FPS`) / `15.40%` (`10 FPS`) | `54` (`30 FPS`) / `76` (`10 FPS`) | `24.561` (`0578` 30fps) / `47.059` (`0578` 10fps); `14.035` (`0577` 30fps) / `11.765` (`0577` 10fps) | `0.0625` (`0578` 30fps) / `0.0` (`0578` 10fps, `0577`) | `N/A (M3)` | `00263e3` · [M1_visdrone_b0.json](./eval/results/M1_visdrone_b0.json) |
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


### 2.6. M1 Dataset QA & ONNX Parity Verification (`00263e3`, `RTX 5060` + `i7-10700`)

| Hạng mục kiểm chứng | Kết quả thực đo | Ghi chú / Artifact |
|---|---|---|
| **Dataset `LPD`** (`duydieunguyen/licenseplates`) | `3,384` train / `1,118` val (`LpV=3,534`, `LpD=1,586`); loại `5` degenerate + `75` duplicate | `data/prepared/lpd/audit_report.json`, `qa_gate --all PASS` |
| **Dataset `LPR`** (`wirqhuy/vietnamese-license-plate-ocr`) | `5,256` train / `1,292` val; `vn_regex_valid_rate = 98.24%`; loại `91` dupes + `4` label conflicts | `data/prepared/lpr/audit_report.json`, `qa_gate --all PASS` |
| **VN Clips** (`VID_1908` `IMG_0578` & `IMG_0577`) | `2` clip `60s` (`1920x1080` & `3840x2160`), `zero session/gap leakage` | `data/prepared/vn_clips/manifest.json` |
| **4-Gate ONNX Parity** (`50` frames `IMG_0578`) | `CPU`: `recall=0.9992`, `prec=0.9983`, `cls=1.0`, `IoU=0.9993`; `CUDA`: `recall=1.0`, `prec=0.9983`, `cls=1.0`, `IoU=0.9995` | [M1_onnx_parity.json](./eval/results/M1_onnx_parity.json) (`all_passed=true`) |
