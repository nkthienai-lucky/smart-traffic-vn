# STATUS — Trạng thái Triển khai & Benchmark Ledger (`smart-traffic-vn`)

> **Quy tắc bất biến:** Mọi ô trong **Benchmark Ledger** dưới đây **tuyệt đối không được điền số ước lượng**. Mọi kết quả chỉ được cập nhật sau khi chạy script benchmark thực tế kèm **Git SHA**, **Dataset Split**, **Hardware Profile** và đường dẫn artifact JSON/Log tái lập.

---

## 1. Trạng thái Milestone (`M0–M6`)

| Milestone | Phạm vi chính | Trạng thái | Điều kiện hoàn thành (Exit Gate) |
|---|---|---|---|
| **M0** | Khởi tạo repo độc lập `smart-traffic-vn`, PRD, Kiến trúc All-Nano, Kiểm kê Drive (`VID_2107`/`VID_1908`) & Kaggle (`LPD`/`LPR`), Thuật toán, Quy chuẩn lỗi & 4 ADRs | **Done** | Đầy đủ `README`, `STATUS`, `LESSONS`, `docs/01..05`, `docs/adr/ADR-001..004`, liên kết sạch, commit trên `main` |
| **M1** | Dựng Layer 6+2 (`./ops/verify.sh` + CI + `ruff TID251` + `mypy --strict`), `uv` `3.12` (`RTX 5060 sm_120`), tải chọn lọc `IMG_0578.MOV` & `IMG_0577.MOV`, tải & QA **chỉ 2 bộ Kaggle** (`duydieunguyen/licenseplates`, `wirqhuy/vietnamese-license-plate-ocr`), `BaseDetector` + `BaselineByteTrack` + `YOLO11n` Zero-Shot + Proxy Metrics + `VisDrone B0` | **Done** | `./ops/verify.sh` PASS (`33 passed` in `1.18s`), `qa_gate --all` PASS, 4-gate ONNX parity PASS (`CPU` & `CUDA`), ghi nhận `M1_vn_proxy_baseline.json`, `M1_visdrone_b0.json` & `M1_onnx_parity.json` thật, `test_m1_smoke.py` PASS |
| **M2** | Data-Centric Fine-Tuning cho **Nano Vehicle Detector** (`YOLO11n_vn_e1` + contract `Apache-2.0` `OnnxEndToEndNanoDetector`), `gdown` Public Drive HTTP, `HardCaseMiner` + Teacher `YOLO11l` + **Perspective-Aware `C-BIoU + NSA Kalman`** | **Done** | `./ops/verify.sh` PASS (`49 passed`), `qa_gate --all --require-m2` PASS (`751` mined frames, zero leakage), 4-gate ONNX parity PASS (`CPU` & `CUDA`), VN Silver Val `mAP50: 0.3533 -> 0.4938` (`motorbike: 0.3541 -> 0.6719`), `Perspective C-BIoU+NSA` +2.17 HOTA (`E1` 10 FPS) & giảm frag/ghost trên mọi clip VN (`M2_*.json`) |
| **M3** | **4-Corner Nano LPD** (`YOLO11n-pose` `LpD`/`LpV` vs Box Baseline) + Perspective Warp + 2-Line Split + **Nano LPR OCR** (`NanoPlateCRNN` 1.47M `Apache-2.0`/`MIT`) + **Lazy Trigger + Temporal Voting & VN Grammar** | **Done** | `./ops/verify.sh` PASS (`63 passed`), `test_m3_smoke.py` + `qa_gate --all --require-m2` PASS, LPD/OCR 4-gate+prob parity PASS (`CPU` & `CUDA`), 4-corner rectify+split nâng Static Val Exact Match `0.5929 -> 0.6811` (`H>=20`: `0.6400 -> 0.7482`) & ±25° Tilt `0.3000 -> 0.5800` (`+28.0 pt`), Temporal Voting `VN-Regex 0.9720 -> 0.9920`, Lazy LPR giảm `95.04–99.53%` calls (`M3_*.json`) |
| **M4** | Hiệu chuẩn **Homography**, đo tốc độ đa khung hình (lọc nhiễu vùng xa), đếm lưu lượng theo loại xe & phát hiện vi phạm (ngược chiều/sai làn/dừng sai) kèm Anti-FA FSM | **Done** | `./ops/verify.sh` PASS (`98 passed`), `6/6` integration + `qa_gate --all --require-m2` PASS, Synthetic Speed `MAE = 0.207 km/h`, Far-Field Guard chặn `30/30` (vs `24/30` ảo `>160 km/h` max `1809.47 km/h`), FSM `P=1.0, R=1.0, FA=0.0`, 4 clip VN `p50=27.69–34.31 km/h` (`0` tốc độ ảo `>160 km/h`, `0` vi phạm giả từ `person`, `0.592–1.661 ms/frame`, `33.92–60.07` E2E FPS) ([`63b4378`](./eval/results/M4_vn_analytics_replay.json)) |
| **M5** | Tối ưu Edge: **GPU Profile** (`FFmpeg NVDEC + TRT 10.16 FP16` & `INT8` gated) + **CPU/NPU Profile** (`ONNX Runtime / OpenVINO` + Adaptive Detect Stride + Motion Gate) + `MediaMTX` + FastAPI UI + `Rerun .rrd` | **Done** | `./ops/verify.sh` PASS (`93 passed`), `5/5` integration PASS (`test_m5_smoke.py`), Profile A GPU **`55.88–84.71 FPS`** (`NVDEC+TRT FP16`, `493.1–585.1 MiB` VRAM), Profile B CPU OpenVINO **`60.95–80.61 FPS`** (+53–55% vs ORT CPU), `CV_MODEL_004` Precision Gate chặn INT8 collapse & fallback FP16, Soak `1,800` frames **`0.0 MiB` RSS/VRAM drift** ([`a47039c`](./eval/results/M5_edge_profiles_benchmark.json)) |
| **M6** | Kiểm thử E2E toàn diện trên clip thực tế `VID_2107` / `VID_1908`, Post-Mortem Audit, chốt danh sách module trích xuất sang **`cv-edge-sdk`** (Shared Phase sau Project 2) | **Done** | `./ops/verify.sh` (`98 passed`), `6/6` integration tests (`tests/integration/` gồm `test_m6_e2e.py`) & `qa_gate` PASS; **`8/8` E2E runs PASS** (4 clip VN × GPU `48.00–83.91 FPS` & CPU `43.65–180.80 FPS`), SQLite WAL + FastAPI WS JPEG + `.rrd`, `0` tốc độ `>160 km/h` ([`63b4378`](./eval/results/M6_e2e_verification.json)) · [Post-Mortem & `cv-edge-sdk`](./docs/06-POST-MORTEM-AND-CV-EDGE-SDK-EXTRACTION.md) |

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
| **Perspective-Aware `C-BIoU + NSA`** (`B0` / `E1`) | `30 / 15 / 10 FPS` | `B0`: `22.86 / 21.73 / 20.04%` · **`E1`: `23.21 / 21.77 / 19.82%`** | `B0`: `19.81 / 18.34 / 16.29%` · `E1`: `22.12 / 19.85 / 17.41%` | `B0`: `55 / 55 / 54` · `E1`: `459 / 285 / 241` | **`E1 10fps`**: `670.59` (`0577`) / `317.65` (`0578`) / `200.00` (`105650`) / `176.47` (`113031`) | **`E1 10fps`**: `0.0227` (`0577`) / `0.0612` (`0578`) / `0.0` (`105650`, `113031`) | `M3 VN Proxy`: `0.0` (`105650`) / `0.6842` (`113031`) / `0.7273` (`0578`) / `0.9730` (`0577`); Stress `0.4240` | `aec0ff5` / `000a711` · [M2_tracker_ablation.json](./eval/results/M2_tracker_ablation.json) · [M3_vn_lpr_proxy.json](./eval/results/M3_vn_lpr_proxy.json) |

### 2.3. 4-Corner Nano LPD (`duydieunguyen/licenseplates` — 70/30 Val Split, `1,118` images)

| Model LPD Nano | Tham số / Size | `mAP50` (`LpD` 1 dòng) | `mAP50` (`LpV` 2 dòng) | Corner Error (norm diag) | Latency (ms) | Git SHA / Artifact |
|---|---|---|---|---|---|---|
| `YOLO11n` Box-Only Baseline | `2,605,126` PT / `2,615,081` ONNX · `10.08 MiB` | `0.9897` (`all=0.9843`, `mAP50-95=0.8856`) | `0.9789` | `N/A` | `7.717` GPU P50 · `14.816` GPU P95 · `14.995` CPU P95 | `000a711` · [M3_lpd_ablation.json](./eval/results/M3_lpd_ablation.json) |
| **`YOLO11n-pose` (4-Corner Polygon)** | `2,662,458` PT / `2,683,116` ONNX · `10.35 MiB` | **`0.9901`** (`all=0.9844`, `mAP50-95=0.8854`) | **`0.9788`** (`Pose mAP50=0.989`) | **`0.02809`** (`2.81%` diag) | `15.995` GPU P50 · `21.601` GPU P95 · `16.218` CPU P95 | `000a711` · [M3_lpd_ablation.json](./eval/results/M3_lpd_ablation.json) |

### 2.4. Nano LPR OCR & Temporal Voting (`wirqhuy/vietnamese-license-plate-ocr` `1,292` val + Stress + `VID_*` Tracks)

| Cấu hình LPR | Exact Match (Static / `H>=20` / `±25°` Tilt) | CER (`Static` / `±25°` Tilt) | Temporal Voting Exact / Consensus | VN-Regex Valid Rate | Lazy LPR Call Reduction | Git SHA / Artifact |
|---|---|---|---|---|---|---|
| `raw_resize` Baseline (`NanoPlateCRNN` 1.47M) / Axis-Crop (`±25°` Tilt) | `0.5929` (`H>=20`: `0.6400`; `±25°` Axis-Crop: `0.3000`) | `0.1231` (`H>=20`: `0.0946`; `±25°`: `0.3507`) | `N/A` | `0.9466` (`±25°`: `0.7880`) | `0%` | `000a711` · [M3_lpr_ablation.json](./eval/results/M3_lpr_ablation.json) |
| `rectify_4corner` + 2-Line Split + `VN Grammar` (Single-Frame) | **`0.6811`** (`+8.82 pt` · `H>=20`: **`0.7482`** · `±25°` Warp: **`0.5800`**) | **`0.1159`** (`H>=20`: `0.0831` · `±25°`: **`0.2645`**) | `N/A` | **`0.9644`** (`H>=20`: **`0.9717`**) | `0%` (static) | `000a711` · [M3_lpr_ablation.json](./eval/results/M3_lpr_ablation.json) |
| **4-Corner Warp + Lazy Gate + Temporal Voting** | `0.6840` single noisy (`250` stress) -> `VN Clip`: `0.9294–1.000` single-read regex | `0.1271` single -> **`0.1212`** voted | **`0.7000`** (`2-line: 0.6599->0.6802`) · `VN Clip` conf `1.000/0.9231/0.7143/0.2000` (`105650/113031/0577/0578`) | **`0.9920`** (`+2.0 pt` noisy stress) | **`95.04%–99.53%`** (`28.03–56.95` E2E FPS, `681.1 MiB` VRAM) | `000a711` · [M3_lpr_ablation.json](./eval/results/M3_lpr_ablation.json) · [M3_vn_lpr_proxy.json](./eval/results/M3_vn_lpr_proxy.json) |

### 2.5. Ma trận Hiệu năng Edge (GPU vs CPU/NPU)

| Profile & Runtime | Phần cứng đo | Model Stack | Effective FPS | E2E Latency P95 | Peak VRAM / RAM | Tổng dung lượng Engine/ONNX | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|
| **Profile A (GPU)**: `FFmpeg NVDEC + TRT 10.16 FP16` (`stride=1`) | `RTX 5060 8 GiB` (`sm_120`) | Full All-Nano Cascade (`veh+lpd+ocr` + M4 Analytics) | **`55.88 FPS`** (`1080p`) · **`84.71 FPS`** (`4K`) | `33.06 ms` (`1080p`) · `23.09 ms` (`4K`) | `493.1–585.1 MiB` VRAM · `1,150.44–1,697.69 MiB` RSS | **`19.348 MiB`** (`FP16` `.engine`×3) | `a47039c` · [M5_edge_profiles_benchmark.json](./eval/results/M5_edge_profiles_benchmark.json) |
| **Profile A-INT8**: `TRT INT8` (`CV_MODEL_004` Precision Gated) | `RTX 5060 8 GiB` (`sm_120`) | PTQ INT8 (`train` calib) -> **`CV_MODEL_004` Rejected -> Auto Fallback `FP16`** | **`56.32 FPS`** (`1080p`) · **`83.03 FPS`** (`4K`) *(fallback `FP16`)* | `29.281 ms` (`1080p`) · `20.16 ms` (`4K`) | `539.1–631.1 MiB` VRAM · `1,159.89–1,697.69 MiB` RSS | `21.176 MiB` (`INT8` gated) / `19.348 MiB` active `FP16` | `a47039c` · [M5_precision_gate_int8.json](./eval/results/M5_precision_gate_int8.json) |
| **Profile B (CPU/NPU)**: `OpenVINO 2026.5 IR` + `Stride=3` + `MotionGate` (`720p`) | `i7-10700` CPU | Full All-Nano Cascade (`OpenVINO CPU` vs `ORT CPU`) | **`80.61 FPS`** (`1080p`) · **`60.95 FPS`** (`4K`) *(vs `ORT CPU`: `51.83 / 39.70 FPS`)* | `59.991 ms` (`1080p`) · `52.714 ms` (`4K`) | `1,577.74–2,206.24 MiB` RSS *(vs `ORT`: `1,697.69–2,439.39 MiB`)* | `26.472 MiB` (`IR FP32` `.xml+.bin`) / `26.153 MiB` (`ONNX`) | `a47039c` · [M5_edge_profiles_benchmark.json](./eval/results/M5_edge_profiles_benchmark.json) |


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

### 2.8. M3 4-Corner LPD + NanoPlateCRNN OCR ONNX Parity & QA (`000a711`, `RTX 5060` + `i7-10700`)

| Hạng mục kiểm chứng | Kết quả thực đo | Ghi chú / Artifact |
|---|---|---|
| **M3 On-Disk QA (`LPD` + `LPR` + `M2 FT`)** | `4,502` LPD (`17-col` labels verified) · `6,548` LPR crops (`36` observed / `37` schema alphabet, `W=0`) · `8` VN clips | `qa_gate --all --require-m2 PASS` |
| **`lpd_pose_4corner` ONNX Parity (`50` img)** | `CPU`: `recall=1.0, prec=1.0, cls=1.0, IoU=0.9990, kpt_err=0.011px`; `CUDA`: `recall=1.0, prec=1.0, cls=1.0, IoU=0.9986, kpt_err=0.024px` | [M3_lpd_onnx_parity.json](./eval/results/M3_lpd_onnx_parity.json) (`all_passed=true`) |
| **`lpr_ocr_nano` ONNX Parity (`200` crops)** | `CPU`: `exact=1.0, mean_diff=1e-6, max_prob=1.8e-5`; `CUDA`: `exact=1.0, mean_diff=0.000856, max_prob=0.009401` | [M3_ocr_onnx_parity.json](./eval/results/M3_ocr_onnx_parity.json) (`all_passed=true`) |
| **VN LPR Cascade E2E (`4` val/test clips)** | `4.045ms` GPU P50 / `2.339ms` CPU P95 OCR; `28.03–56.95` E2E FPS, `lazy_reduction=95.04–99.53%`, `681.1 MiB` VRAM, `2,599.55 MiB` RSS | [M3_vn_lpr_proxy.json](./eval/results/M3_vn_lpr_proxy.json) |

### 2.9. M4 Homography Speed, Line Crossing & Violation FSM Verification (`63b4378`, `RTX 5060` + `i7-10700`)

| Hạng mục kiểm chứng | Kết quả thực đo | Ghi chú / Artifact |
|---|---|---|
| **Synthetic Perspective Speed (`10/15/30 FPS`, `20–100 km/h`, jitter `±1.5px`)** | Overall `MAE = 0.207 km/h`, `RMSE = 0.297 km/h`, worst cell `0.922 km/h` (`10 FPS @ 100 km/h`) | [M4_speed_and_fsm_synthetic_eval.json](./eval/results/M4_speed_and_fsm_synthetic_eval.json) |
| **Far-Field Uncertainty Guard Ablation (`y=225m`, `±2px`, `15 FPS`)** | **Guard OFF:** `24/30` tốc độ ảo `> 160 km/h` (max `1809.47 km/h`) · **Guard ON:** chặn `30/30`, **`0` tốc độ ảo `> 160 km/h`** | [M4_speed_and_fsm_synthetic_eval.json](./eval/results/M4_speed_and_fsm_synthetic_eval.json) |
| **Synthetic FSM & Line Crossing (`WRONG_WAY`, `WRONG_LANE`, `ILLEGAL_STOP`, `OVERSPEED`)** | `TP = 4, FP = 0, FN = 0` (`Precision = 1.0`, `Recall = 1.0`, `FA Rate = 0.0`); đếm `toward_cam: 1 car`, `away_from_cam: 1 motorbike, 1 car` | [M4_speed_and_fsm_synthetic_eval.json](./eval/results/M4_speed_and_fsm_synthetic_eval.json) |
| **VN Live Analytics Replay (`vid1908_img0577_test_01`, `300f`, photogrammetric calib)** | `cond_norm=3.60`; `1,816` speed samples: `p50=28.05 / p95=32.72 / max=35.43 km/h`, `>160=0`; flow `away={27 moto, 1 car}`; `0` violations; `1.661 ms/f` (`33.92` E2E FPS) | [M4_vn_analytics_replay.json](./eval/results/M4_vn_analytics_replay.json) |
| **VN Live Analytics Replay (`vid1908_img0578_val_01`, `300f`, photogrammetric calib)** | `cond_norm=4.21`; `455` speed samples: `p50=27.69 / p95=33.56 / max=36.26 km/h`, `>160=0`; flow `away={5 moto, 1 car}`; `0` violations; `0.787 ms/f` (`46.37` E2E FPS) | [M4_vn_analytics_replay.json](./eval/results/M4_vn_analytics_replay.json) |
| **VN Live Analytics Replay (`vid2107_105650_val_01`, `300f`, photogrammetric calib)** | `cond_norm=3.51`; `176` speed samples: `p50=28.26 / p95=39.95 / max=41.30 km/h`, `>160=0`; flow `away={1 moto}`; `0` violations; `0.763 ms/f` (`53.63` E2E FPS) | [M4_vn_analytics_replay.json](./eval/results/M4_vn_analytics_replay.json) |
| **VN Live Analytics Replay (`vid2107_113031_test_01`, `300f`, photogrammetric calib)** | `cond_norm=4.38`; `479` speed samples: `p50=34.31 / p95=45.88 / max=51.83 km/h`, `>160=0`; flow `away={6 moto, 3 truck, 2 car}`; `0` violations; `0.592 ms/f` (`60.07` E2E FPS), `745.1 MiB` VRAM, `2,424.55 MiB` RSS | [M4_vn_analytics_replay.json](./eval/results/M4_vn_analytics_replay.json) |

### 2.10. M5 Edge Export, `CV_MODEL_004` INT8 Precision Gate & 1,800-Frame Soak Test (`a47039c`, `RTX 5060` + `i7-10700`)

| Hạng mục kiểm chứng | Kết quả thực đo | Ghi chú / Artifact |
|---|---|---|
| **`TRT FP16` vs `FP32` Accuracy (`val` splits)** | `vehicle mAP50`: `0.4938 -> 0.4937` (`-0.0001`); `lpd mAP50`: `0.9844 -> 0.9844` (`0.0000`); `ocr ExactMatch`: `0.6811 -> 0.6788` (`-0.0023`) | [M5_precision_gate_int8.json](./eval/results/M5_precision_gate_int8.json) |
| **`TRT INT8` PTQ `CV_MODEL_004` Gate (`train` calib)** | `vehicle`: `0.0759` (`drop=0.4179 > 0.015`); `lpd`: `0.9250` (`drop=0.0594 > 0.015`); `ocr`: `0.0000` (`drop=0.6811 > 0.015`) -> **Auto Fallback `trt_fp16`** | [M5_precision_gate_int8.json](./eval/results/M5_precision_gate_int8.json) |
| **1,800-Frame Soak Test (`NVDEC + TRT FP16 + WAL + Rerun`)** | `1,800` frames in `49.1 s` (`38.53 FPS`, `49.796 ms` P95); `300/900/1800` checkpoints: RSS `2,439.39 -> 2,439.39 -> 2,439.39 MiB` (**`0.0 MiB` drift**), VRAM `982.26 MiB` (**`0.0 MiB` drift**); `WAL` (`193` flow, `30` plates, `60` telemetry); `.rrd = 41.402 MiB` | [M5_soak_test.json](./eval/results/M5_soak_test.json) |
| **API / OpenVINO / Ingest / CI Hygiene** | `93` unit/property tests + `5` integration tests (`test_m5_smoke.py`) PASS; FastAPI REST + WS `CV_API_001` 503/drop verified; OpenVINO vs ORT synthetic parity `< 1e-4` | `./ops/verify.sh`, `tests/integration/test_m5_smoke.py` |

### 2.11. M6 Full 4-Clip E2E Verification (`63b4378`, GPU `NVDEC+TRT FP16` & CPU `OpenVINO+Stride=3`)

| Clip (`VID_1908` / `VID_2107`) | Profile A GPU (`NVDEC + TRT FP16` + `.rrd` + WS JPEG) | Profile B CPU (`OpenVINO IR + Stride=3 + MotionGate`) | Artifacts & Gates |
|---|---|---|---|
| `vid1908_img0577_test_01` (`4K`, `300f`) | `48.00 FPS` (`P95=33.906 ms`), `493.1 MiB` VRAM, `max=35.47 km/h` (`>160=0`), `flow=28` (`27 moto, 1 car`), `10` plates, `.rrd=4.574 MiB` | `43.65 FPS` (`det=102`, `P95=75.54 ms`), `max=35.34 km/h`, `flow=28` (`27 moto, 1 car`) | WAL + WS JPEG + PASS ([M6_e2e_verification.json](./eval/results/M6_e2e_verification.json)) |
| `vid1908_img0578_val_01` (`1080p`, `300f`) | `61.48 FPS` (`P95=32.407 ms`), `539.1 MiB` VRAM, `max=36.71 km/h` (`>160=0`), `flow=7` (`6 moto, 1 car`), `5` plates, `.rrd=5.288 MiB` | `76.87 FPS` (`det=69`, `skip=105`), `max=36.88 km/h`, `flow=6` (`5 moto, 1 car`) | WAL + WS JPEG + PASS ([M6_e2e_verification.json](./eval/results/M6_e2e_verification.json)) |
| `vid2107_105650_val_01` (`4K`, `300f`) | `80.81 FPS` (`P95=16.576 ms`), `585.1 MiB` VRAM, `max=41.50 km/h` (`>160=0`), `flow=1`, `vio=0`, `3` plates, `.rrd=5.449 MiB` | `180.80 FPS` (`det=32`, `skip=224`), `max=44.59 km/h`, `flow=0`, `vio=0`, `1` plate | WAL + WS JPEG + PASS ([M6_e2e_verification.json](./eval/results/M6_e2e_verification.json)) |
| `vid2107_113031_test_01` (`4K`, `300f`) | `83.91 FPS` (`P95=21.887 ms`), `631.1 MiB` VRAM, `max=51.83 km/h` (`>160=0`), `flow=11` (`6 moto, 3 truck, 2 car`), `vio=0`, `10` plates, `.rrd=4.394 MiB` | `55.21 FPS` (`det=102`, `P95=69.656 ms`), `max=48.68 km/h`, `flow=11`, `vio=0`, `6` plates | WAL + WS JPEG + PASS ([M6_e2e_verification.json](./eval/results/M6_e2e_verification.json)) |

---

### 2.12. V2 Upgrade: Multi-Source `YOLO11n_vn_v2` (`480×832`) + Rust Tracker Core + Async TRT LPR & 4-Stream Scaling (`RTX 5060`)

| Hạng mục nâng cấp & Kiểm chứng | Kết quả Before (`E1` / Old Python) | Kết quả After (`V2` + Rust + Async LPR) | Ghi chú / Artifact |
|---|---|---|---|
| **Dataset `vn_vehicle_v2` (`YOLO11x` + VisDrone + COCO)** | `vn_vehicle_ft`: `560` train / `191` val, `23,266` boxes (`bicycle=45`) | **`8,410`** ảnh train duy nhất (`10,349` mẫu/epoch: `6,471` VisDrone + `608` COCO + `1,331` VN Deep `YOLO11x`), `191` held-out VN val (`zero leakage`), **`374,479`** boxes (`bicycle=10,866`, `bus=6,275`, `truck=14,603`) | [audit_report.json](./data/prepared/vn_vehicle_v2/audit_report.json) |
| **Silver Val (`191` VN Val, `OnnxNanoDetector 0.10/0.70`)** | `mAP50=0.5167` (`mAP50-95=0.3389`; `moto=0.6899, car=0.6621, bus=0.4826, truck=0.5258, bicycle=0.0, person=0.7395`) | **`mAP50=0.5968`** (**`+8.01 pt`**), **`mAP50-95=0.4362`** (**`+9.73 pt`**); `moto=0.7622, car=0.7412, bus=0.5906, bicycle=0.1587, person=0.8064` *(Ultralytics `best.pt`: `mAP50=0.677, mAP50-95=0.486, bicycle=0.351`)* | `2,606,098` params (`6.3 GFLOPs`); `PT vs TRT FP16` 4-gate parity PASS (`recall=0.9923, prec=0.9902, cls=1.0, IoU=0.9859`); [M7_v2_upgrade_benchmark.json](./eval/results/M7_v2_upgrade_benchmark.json) |
| **VisDrone MOT-val (`frame_step=3`, `951` frames)** | `E1 Old Py`: `HOTA=19.99%`, `DetA=9.76%`, `IDF1=17.90%`, `MOTA=6.42%`, `tracker=1.1387 ms/f` | **`V2 + Rust`**: **`HOTA=37.79%`** (`+17.80 pt`), **`DetA=32.00%`** (`+22.24 pt`), **`IDF1=45.55%`** (`+27.65 pt`), **`MOTA=30.49%`**, **`tracker=0.1617 ms/f`** (**`15.9x`** vs V2 Py `2.5665 ms/f`; `100%` ID parity, `0.0` bbox diff) | `21,821` outputs, `mismatches=0`; [M7_v2_upgrade_benchmark.json](./eval/results/M7_v2_upgrade_benchmark.json) |
| **Dense Clip (`clip_dense_105650`, `300f`, `100+` obj)** | `E1 Old Py`: `trk_mean=64.77` (`35%` drop), `unique=167`, `short<=15f=27`, `trk_mean_ms=4.951 ms` | **`V2 Rust`**: `trk_mean=66.52 / det_mean=83.75`, `unique=147`, **`short<=15f=12`** (**`-55.6%`**), **`trk_mean_ms=0.904 ms` (`P95=0.445 ms`)**, `100%` parity (`19,955` outputs, `max_abs_bbox_diff=0.0`) | [crates/tracker-rs](./crates/tracker-rs/Cargo.toml), [M7_v2_upgrade_benchmark.json](./eval/results/M7_v2_upgrade_benchmark.json) |
| **`1-Stream` E2E (`NVDEC+TRT`, Dense `100+`, LPR ON)** | Sync LPR (`E1` pass-2): `41.6 FPS` (`LPR max=106.24 ms`) · `V2 Sync`: `66.99 FPS` (`P95=25.376 ms`) | **`V2 AsyncLprWorker` (`stride=1`)**: **`69.71 FPS`** (`P95=19.654 ms`, `743.1 MiB` VRAM) · **`stride=2`**: **`90.54 FPS`** (`P95=21.078 ms`, `4` confirmed plates, `regex_valid=1.0`) | [async_worker.py](./src/traffic_vn/lpr/async_worker.py), [M7_v2_upgrade_benchmark.json](./eval/results/M7_v2_upgrade_benchmark.json) |
| **`4-Stream B=4` Simultaneous (`100+` obj/stream, LPR ON)** | N/A (static batch=1 engine) | **`76.87` aggregate FPS** (`19.22 FPS/stream`), `batch4_mean=51.625 ms` (`P95=88.406 ms`), `991.1 MiB` VRAM, `0` LPR thread errors (`2` confirmed plates/stream × 4) | Dynamic TRT `(1..4, 3, 480, 832)`; [M7_v2_upgrade_benchmark.json](./eval/results/M7_v2_upgrade_benchmark.json) |

### 2.13. M8 — Wave 0 Optimization (`Zero-Sync GPU`, `OpenVINO 384×640`, Tracker OC-SORT+ORU & Runtime Detection, `RTX 5060` + `i7-10700`)

| Hạng mục kiểm chứng | Before (`M5 / M6 / M7`) | After Wave 0 (`M8`) | Ghi chú / Trade-off & Artifact |
|---|---|---|---|
| **Silver Val `runtime_020_045` (`V2`, 0 retrain)** | `mAP50=0.5137` (`mAP50-95=0.3766`; `moto=0.6734, bicycle=0.0, person=0.7728`) | **`mAP50=0.5507`** (**`+3.70 pt`**), **`mAP50-95=0.4033`** (**`+2.67 pt`**); `moto=0.7023, bicycle=0.1421, person=0.7938` | Nhờ `_FOUR_WHEELER_CLASSES`, `conf_floor_by_class` & sửa 1-to-1 GT matching; [M8_wave0_optimization_benchmark.json](./eval/results/M8_wave0_optimization_benchmark.json) |
| **VisDrone MOT-val (`V2`, `step=3`, `951` frames)** | `v2_rs`: `HOTA=37.79%`, `DetA=32.00%`, `AssA=46.84%`, `IDF1=45.55%`, `IDSW=857` | **`v2_rs`: `HOTA=38.82%`** (**`+1.03 pt`**), **`DetA=33.00%`**, **`AssA=47.88%`**, **`IDF1=46.47%`** (`tracker=0.2054 ms/f`) | `100%` Rust/Py parity (`22,920` out, `0` mismatch, `0.0` diff); đánh đổi `IDSW=857 -> 969` do mở ngưỡng `conf_low=0.16` & Stage 3 ext |
| **Dense Clip (`clip_dense_105650`, `V2`, `v2_rs`)** | `det_mean=83.75` (`bicycle=6`), `unique=147`, `trk_mean_ms=0.904 ms` (`114.75 FPS`) | **`det_mean=97.69`** (**`bicycle=18`**), **`unique=143`**, **`trk_mean_ms=0.354 ms`** (`P95=0.431 ms`), **`134.14 FPS`** (**`+16.9%`**) | `18,948` outputs `0` mismatch; 1-stream GPU LPR ON giữ `62.59–78.33 FPS` (`+16.6% det_mean` làm E2E s1 nhẹ `-4.5%` so với M7 `69.71 FPS`) |
| **`4-Stream B=4` Simultaneous (`100+` obj, LPR ON)** | `76.87` agg FPS (`19.22 FPS/stream`), `wall=12.488s`, `batch4_mean=51.625 ms`, `991.1 MiB` VRAM | **`80.55` agg FPS** (**`20.14 FPS/stream`**), `wall=11.919s`, `batch4_mean=49.742 ms`, **`891.1 MiB` VRAM** (**`-100 MiB`**) | Single-sync GPU `batched_nms` + pinned H2D + shared `_LockedTensorRunner` LPD/OCR + snapshot pre-check; `0` LPR errors (`2` plates/stream) |
| **Profile B CPU (`vid1908_img0578_val_01`, `300f`)** | M5: `80.61 FPS`, `P95=59.991 ms`, `RSS=1577.74 MiB`, `confirmed=0` | **`118.51 FPS`** (**`+47.0%`**), **`P95=32.903 ms`** (**`-45.2%`**), **`RSS=737.62 MiB`** (**`-53.2%`**), **`confirmed=1`** | Static `yolo11n_vn_v2_384x640.xml` (`mAP50=0.5151`, `13.65 ms` mean) + `ov.Core` cache + `PrePostProcessor` + `async_lpr=true`; [M8_wave0_cpu_benchmark.json](./eval/results/M8_wave0_cpu_benchmark.json) |
| **Profile B CPU (`vid1908_img0577_test_01`, `4K`, `300f`)** | M6: `43.65 FPS`, `P95=75.540 ms`, `RSS=2391.29 MiB`, `flow=27 moto+1 car` | **`60.80 FPS`** (**`+39.3%`**), **`P95=52.277 ms`** (**`-30.8%`**), **`RSS=1531.55 MiB`** (**`-35.9%`**), `flow=27 moto+1 car` | Ghi nhận trade-off `stride=3`: `img0577` CPU đạt `0` `confirmed_tracks` (`180` single reads, `79.44%` regex) vì cửa sổ `100` lần detect ngắn |
| **CI Hygiene & Adversarial Audit (`M8`)** | `103` unit/prop + `6` integration PASS | **`107` unit/prop + `6` integration PASS** (`./ops/verify.sh` + `mypy --strict` 60 files) | Đã vá Critical race `AsyncLprWorker.submit()` qua lock-free snapshot pre-check & zero-copy stale prune (`LprCascade`) |

### 2.14. M9 — Wave 1 All-Nano Multi-Camera Re-ID, Rust SIMD Gallery & LPR-Fused MTMC (`OSNet-AIN x0.5` + `tracker-rs`)

| Hạng mục kiểm chứng | Thông số / Baseline | Kết quả M9 (`Wave 1`) | Ghi chú / Artifact |
|---|---|---|---|
| **All-Nano `OSNetAinDualPart` (`256×192`)** | Giới hạn Edge Nano `<= 3.0M` params; train `0`-leakage (`4` VN train clips `1,483/80` tracklets + `6,000` `vn_vehicle_v2/train` RKD `ResNet34-VeRi776`) | **`1,163,928` ONNX params** (`1,934,157` PT train), **`4.59 MB` ONNX / `3.59 MB` TRT FP16**; `val_rank1=0.9500`, `margin=0.3524`, `collapsed=False` | Parity `PT/ONNX = 1.0`, `TRT FP16 min cos = 0.999997`, `OpenVINO min cos = 1.0` (`passed=true`); TRT `B=1` `3.43 ms` (`B=16`: `1.38 ms/crop`), OV `B=1` `7.44 ms`; [M9_reid_train_and_parity.json](./eval/results/M9_reid_train_and_parity.json) |
| **Pure-Rust SIMD Vector Gallery (`crates/tracker-rs`)** | `PythonVectorGallery` (`NumPy`, `top_k=10`) | **`12.32×` faster** @ `N=1,000` (`1.317 ms` vs `16.220 ms` P95) · **`20.35×` faster** @ `N=10,000` (`12.586 ms` vs `256.146 ms` P95) | `max_abs_diff = 1.19e-7` (`1k`) / `1.34e-7` (`10k`), O(1) plate index + LRU/window eviction; [gallery.rs](./crates/tracker-rs/src/gallery.rs), [M9_reid_mtmc_benchmark.json](./eval/results/M9_reid_mtmc_benchmark.json) |
| **Zero-Shot Synthehicle `Online` (`step=3`, `Overall`)** | P1 `E4`: `IDF1=0.3761`, `HOTA=0.3068`, `MOTA=0.4617` (`assoc=82s/86s`) | **`IDF1=0.3708`**, **`HOTA=0.3348`** (**`+2.80 pt`**), **`MOTA=0.5597`** (**`+9.80 pt`**), `reid_skip_ratio=0.9168` | `Town01-N-day`: `IDF1=0.3870, HOTA=0.3588`; `Town01-O-day`: `IDF1=0.3491, HOTA=0.3026`; `online_assoc_p95 <= 5.88 ms`; [M9_reid_mtmc_benchmark.json](./eval/results/M9_reid_mtmc_benchmark.json) |
| **Zero-Shot Synthehicle `Offline HAC` (`Overall`)** | P1 `E5`: `IDF1=0.3918`, `HOTA=0.3213`, `MOTA=0.4617` | **`IDF1=0.4487`** (**`+5.69 pt`**), **`HOTA=0.3707`** (**`+4.94 pt`**), **`MOTA=0.5590`** (**`+9.73 pt`**) | `Town01-N-day`: `IDF1=0.5159, HOTA=0.4181`; `Town01-O-day`: `IDF1=0.3582, HOTA=0.3069`; [associator.py](./src/traffic_vn/mtmc/associator.py) |
| **Simulated VN LPR-Fused Handover & Clone-Guard** | `36` cặp tách early/late trên 2 clip held-out (`val_01`, `test_01`) + `4` lỗi OCR 1 ký tự + `5` clone attack | **Recall `0.8889 -> 0.9722`** (**`+8.33 pt`** nhờ Tier-1 `4` + Tier-1.5 `4`), **`clone_false_merges = 0 / 5`** (`5` anomalies) | Đã lưu SQLite WAL (`global_tracks`, `tracklet_links`, `plate_anomalies`) + REST `/api/v1/global-tracks` & `/api/v1/plate-anomalies`; [M9_reid_mtmc_benchmark.json](./eval/results/M9_reid_mtmc_benchmark.json) |
| **CI Hygiene & Adversarial Audit (`M9`)** | Boundary AST (`zero torch/trt/ultralytics` ở runtime `reid/` & `mtmc/`) | **`117` unit/prop + `6` integration PASS** (`./ops/verify.sh`, `mypy --strict` `72` files) | `Adversarial Branch Auditor M9`: `Critical = 0`; đã vá `4/4` Major (redirect/exclusivity `OnlineMtmcAssociator`, dynamic `>32` batch chunking, sync `world_samples`, orphan `global_tracks` & dedup `plate_anomalies`) |
