# STATUS — Trạng thái Triển khai & Benchmark Ledger (`smart-traffic-vn`)

> **Quy tắc bất biến:** Mọi ô trong **Benchmark Ledger** dưới đây **tuyệt đối không được điền số ước lượng**. Mọi kết quả chỉ được cập nhật sau khi chạy script benchmark thực tế kèm **Git SHA**, **Dataset Split**, **Hardware Profile** và đường dẫn artifact JSON/Log tái lập.

---

## 1. Trạng thái Milestone (`M0–M6`)

| Milestone | Phạm vi chính | Trạng thái | Điều kiện hoàn thành (Exit Gate) |
|---|---|---|---|
| **M0** | Khởi tạo repo độc lập `smart-traffic-vn`, PRD, Kiến trúc All-Nano, Kiểm kê Drive (`VID_2107`/`VID_1908`) & Kaggle (`LPD`/`LPR`), Thuật toán, Quy chuẩn lỗi & 4 ADRs | **Done** | Đầy đủ `README`, `STATUS`, `LESSONS`, `docs/01..05`, `docs/adr/ADR-001..004`, liên kết sạch, commit trên `main` |
| **M1** | Dựng Layer 6+2 (`./ops/verify.sh` + CI + `ruff TID251` + `mypy --strict`), `uv` `3.12` (`RTX 5060 sm_120`), tải chọn lọc `IMG_0578.MOV` & `IMG_0577.MOV`, tải & QA **chỉ 2 bộ Kaggle** (`duydieunguyen/licenseplates`, `wirqhuy/vietnamese-license-plate-ocr`), `BaseDetector` + `BaselineByteTrack` + `YOLO11n` Zero-Shot + Proxy Metrics + `VisDrone B0` | **Done** | `./ops/verify.sh` PASS (`33 passed` in `1.18s`), `qa_gate --all` PASS, 4-gate ONNX parity PASS (`CPU` & `CUDA`), ghi nhận `M1_vn_proxy_baseline.json`, `M1_visdrone_b0.json` & `M1_onnx_parity.json` thật, `test_m1_smoke.py` PASS |
| **M2** | Data-Centric Fine-Tuning cho **Nano Vehicle Detector** (`YOLO11n_vn_e1` + contract `Apache-2.0` `OnnxEndToEndNanoDetector`), `gdown` Public Drive HTTP, `HardCaseMiner` + Teacher `YOLO11l` + **Perspective-Aware `C-BIoU + NSA Kalman`** | **Done** | `./ops/verify.sh` PASS (`49 passed`), `qa_gate --all --require-m2` PASS (`751` mined frames, zero leakage), 4-gate ONNX parity PASS (`CPU` & `CUDA`), VN Silver Val `mAP50: 0.3533 -> 0.4938` (`motorbike: 0.3541 -> 0.6719`), `Perspective C-BIoU+NSA` +2.17 HOTA (`E1` 10 FPS) & giảm frag/ghost trên mọi clip VN (`M2_*.json`) |
| **M3** | **4-Corner Nano LPD** (`LpD`/`LpV` từ `duydieunguyen/licenseplates`) + Perspective Warp + **Nano LPR OCR** (`wirqhuy/vietnamese-license-plate-ocr`) + **Temporal Voting & VN Plate Regex** *(Spec Ready — 7-Layer Guardrails)* | **Spec Ready** | Ablation chứng minh Temporal Voting + 4-Corner Warp vượt Single-Frame Axis-Crop về Exact Match & Valid-Regex Rate, `all_passed: true` ONNX parity |
| **M4** | Hiệu chuẩn **Homography**, đo tốc độ đa khung hình (lọc nhiễu vùng xa), đếm lưu lượng theo loại xe & phát hiện vi phạm (ngược chiều/sai làn/dừng sai) kèm Anti-FA FSM | **Planned** | Speed sanity/MAE đạt ngưỡng mục tiêu, unit tests + replay kiểm chứng ổn định |
| **M5** | Tối ưu Edge: **GPU Profile** (`FFmpeg NVDEC + TRT 10.16 FP16` & `INT8` gated) + **CPU/NPU Profile** (`ONNX Runtime / OpenVINO` + Adaptive Detect Stride + Motion Gate) + `MediaMTX` + FastAPI UI + `Rerun .rrd` | **Planned** | Vượt ngưỡng FPS/Latency/RAM trên cả Profile GPU và Profile CPU, soak test ổn định |
| **M6** | Kiểm thử E2E toàn diện trên clip thực tế `VID_2107` / `VID_1908`, Post-Mortem Audit, chốt danh sách module trích xuất sang **`cv-edge-sdk`** (Shared Phase sau Project 2) | **Planned** | Unit + Integration tests PASS, demo end-to-end tái lập được |

---

## 2. Benchmark Ledger (Chỉ điền số đo thật sau khi chạy)

### 2.1. Vehicle Detector Nano (Baseline Zero-Shot vs Data-Centric Fine-Tuned)

| Model & Biến thể | Số tham số | Kích thước ONNX | Dataset / Split | mAP50 (All) | mAP50 (`motorbike`) | mAP50-95 | VN Proxy Det Stability | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|---|
| `YOLO11n` Zero-Shot (Baseline `B0`) | `2,624,080` (`PyTorch`) / `2,658,290` (`ONNX` w/ consts) | `10.24 MiB` (`FP32`) | `vn_vehicle_ft` Silver Val (`191`) + `VN Clips` (`4`) + `VisDrone` | `0.3533` (`DetA=10.10% VisDrone`) | `0.3541` | `0.2346` | `mean_low_conf=73.14%`; `56.17–82.78 FPS` (ORT CUDA, cached decode) | `aec0ff5` · [M2_detector_ablation.json](./eval/results/M2_detector_ablation.json) |
| **`YOLO11n` Data-Centric FT (`E1`)** | `2,606,098` (`PyTorch`) / `2,640,308` (`ONNX` w/ consts) | `10.17 MiB` (`FP32`) | `vn_vehicle_ft` Silver Val (`191`) + `VN Clips` (`4`) + `VisDrone` | **`0.4938`** (`+14.05 pt`; `DetA=12.63% VisDrone`) | **`0.6719`** (`+31.78 pt`) | **`0.3225`** (`+8.79 pt`) | `mean_low_conf=46.86%`; `35.97–55.71 FPS` (GPU) / `21.06–24.34 FPS` (CPU 10fps); `511.1 MiB` VRAM; `2,854–3,116 MiB` RSS | `aec0ff5` · [M2_detector_ablation.json](./eval/results/M2_detector_ablation.json) · [M2_vn_proxy_e1.json](./eval/results/M2_vn_proxy_e1.json) |
| `OnnxEndToEndNanoDetector` (`Apache-2.0` contract) | Contract-checked (`<= 3M` hard cap) | `<= 12.5 MiB` gate | Synthetic ONNX `1xQx4 + 1xQxC` (`CPU ORT`) | `Contract Verified (M2)` *(full external weights out of M2 scope)* | `N/A` | `N/A` | `OnnxEndToEndNanoDetector` parity contract + `CV_MODEL_005` verified via `onnx.helper` graphs | `aec0ff5` · [rtdetr_onnx_adapter.py](./src/traffic_vn/detectors/rtdetr_onnx_adapter.py) |

### 2.2. Perspective-Aware Single-Camera Tracking (`VisDrone` + VN Traffic Proxy)

| Cấu hình Tracker | FPS giả lập | HOTA (`VisDrone`) | IDF1 (`VisDrone`) | IDSW (`VisDrone`) | VN Proxy Frag Rate (/1k) | Short-Track Ghost Ratio (M1+) | LPR Flip Rate (M3+) | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|---|
| Standard `ByteTrack` Baseline (`B0` / `E1`) | `30 / 15 / 10 FPS` | `B0`: `22.34 / 20.06 / 18.20%` · `E1`: `22.47 / 19.39 / 17.65%` | `B0`: `19.87 / 17.35 / 15.40%` · `E1`: `21.81 / 17.82 / 16.08%` | `B0`: `53 / 69 / 76` · `E1`: `457 / 317 / 243` | `E1 10fps`: `682.35` (`0577`) / `329.41` (`0578`) / `235.29` (`105650`) / `211.77` (`113031`) | `E1 10fps`: `0.0337` (`0577`) / `0.0980` (`0578`) / `0.0` (`105650`) / `0.0667` (`113031`) | `N/A (M3)` | `aec0ff5` · [M2_tracker_ablation.json](./eval/results/M2_tracker_ablation.json) |
| `C-BIoU + NSA Kalman` (`B0` / `E1`) | `30 / 15 / 10 FPS` | `B0`: `22.90 / 21.72 / 20.05%` · `E1`: `23.20 / 21.78 / 19.75%` | `B0`: `19.86 / 18.32 / 16.31%` · `E1`: `22.16 / 19.89 / 17.44%` | `B0`: `54 / 55 / 54` · `E1`: `449 / 281 / 236` | `E1 10fps`: `670.59` (`0577`) / `317.65` (`0578`) / `188.24` (`105650`) / `176.47` (`113031`) | `E1 10fps`: `0.0227` (`0577`) / `0.0612` (`0578`) / `0.0` (`105650`, `113031`) | `N/A (M3)` | `aec0ff5` · [M2_tracker_ablation.json](./eval/results/M2_tracker_ablation.json) |
| **Perspective-Aware `C-BIoU + NSA`** (`B0` / `E1`) | `30 / 15 / 10 FPS` | `B0`: `22.86 / 21.73 / 20.04%` · **`E1`: `23.21 / 21.77 / 19.82%`** | `B0`: `19.81 / 18.34 / 16.29%` · `E1`: `22.12 / 19.85 / 17.41%` | `B0`: `55 / 55 / 54` · `E1`: `459 / 285 / 241` | **`E1 10fps`**: `670.59` (`0577`) / `317.65` (`0578`) / `200.00` (`105650`) / `176.47` (`113031`) | **`E1 10fps`**: `0.0227` (`0577`) / `0.0612` (`0578`) / `0.0` (`105650`, `113031`) | `N/A (M3)` | `aec0ff5` · [M2_tracker_ablation.json](./eval/results/M2_tracker_ablation.json) |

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

### 2.7. M2 Corpus, QA, Teacher Spot-Check & E1 Parity Verification (`aec0ff5`, `RTX 5060` + `i7-10700`)

| Hạng mục kiểm chứng | Kết quả thực đo | Ghi chú / Artifact |
|---|---|---|
| **M2 Video Corpus (`VID_2107` + `VID_1908`)** | `8` clips (`4 train` từ 2 session `100801`/`101121`, `2 val`, `2 test` độc lập session), `zero leakage` | `data/prepared/vn_clips/manifest.json` |
| **Hard-Case Miner + Teacher `YOLO11l` (`1280px`)** | `751` frames không trùng pHash (`560 train` / `191 val`), `23,266` boxes (`motorbike=9,310`, `person=9,264`, `car=3,529`, `truck=928`, `bus=190`, `bicycle=45`); spot check trực quan sạch | `data/prepared/vn_vehicle_ft/audit_report.json`, `spot_check_100.jpg`, `qa_gate --all --require-m2 PASS` |
| **`E1` 4-Gate ONNX Parity (`class_mode=canonical`)** | `CPU`: `recall=0.9997`, `prec=0.9990`, `cls=0.9990`, `IoU=0.9993`; `CUDA`: `recall=1.0`, `prec=0.9990`, `cls=0.9997`, `IoU=0.9996` | [M2_e1_onnx_parity.json](./eval/results/M2_e1_onnx_parity.json) (`all_passed=true`) |
