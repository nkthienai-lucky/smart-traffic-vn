# Smart-Traffic-VN

**All-Nano Edge Vietnamese Traffic Analytics, 4-Corner LPR Temporal Voting, Homography Speed & Data-Centric CV**

> **Trạng thái:** **`M0–M23 Complete`** (`All-Nano Edge Cascade, YOLO11n_vn_v4 Gold-Val, OSNet-AIN v3 Multi-Cam Re-ID, VeRi-776 & CityFlow S02 Dual-Filtered TTA MTMC, cv-edge-sdk v0.2.1, FastAPI /ready /metrics, Verified CPU/GPU Docker Stack & 4-Cam Live Showcase`; chi tiết số đo & Git SHA xem [`STATUS.md`](./STATUS.md); **những số nào là validation, in-domain hay tune trên tập báo cáo: xem [Giới hạn của các số đo](#giới-hạn-của-các-số-đo)**)  
> Dự án thứ hai (**Project 2**) trong không gian [`AI-Engineer-CV`](https://github.com/nkthienai-lucky/AI-Engineer-CV-Roadmap), triển khai theo mô hình **Independent Polyrepo** nằm ngang hàng với [`edge-mtmc-tracker`](https://github.com/nkthienai-lucky/edge-mtmc-tracker) (`M0–M7 Complete`).

**`smart-traffic-vn`** giải quyết trực diện các bài toán đặc thù của **giao thông đường phố Việt Nam** trên phần cứng **Edge giới hạn tài nguyên**:
1. **All-Nano Edge Cascade (`<= 3M` tham số mỗi model):** Toàn bộ pipeline từ phát hiện phương tiện, phát hiện 4 góc biển số đến đọc ký tự OCR đều sử dụng kiến trúc **Nano**, tối ưu chạy mượt cả trên **Edge GPU** (`RTX 5060` / `Jetson` qua `TensorRT FP16/INT8`) lẫn **Edge CPU / NPU** (`ONNX Runtime` / `OpenVINO` + Adaptive Detect Stride + Motion Gate).
2. **Xe máy mật độ cao & góc camera xiên (`10–15 FPS`):** Fine-tune Data-Centric trên video giao thông Việt Nam thực tế (`VID_2107`, `VID_1908`) kết hợp **Perspective-Aware Tracking (`C-BIoU + NSA Kalman`)** bù biến dạng phối cảnh theo chiều sâu ảnh.
3. **LPR 4 góc + Biển số 1 dòng / 2 dòng (`LpD` / `LpV`) + Temporal Voting:** Dự đoán 4 điểm góc biển số để nắn phẳng phối cảnh (*Perspective Rectification*), đọc bằng OCR Nano siêu nhẹ và tổng hợp đa khung hình có trọng số chất lượng kèm kiểm tra ngữ pháp biển số Việt Nam.
4. **Đo tốc độ Homography & Chống báo động giả:** Quy chiếu điểm chân xe xuống mặt đường thực tế, lọc nhiễu vùng xa, đếm lưu lượng đa làn và phát hiện vi phạm.
5. **Data-Centric Active Learning & Proxy Metrics:** Khai thác các ca khó từ video thực tế không có nhãn GT đầy đủ, kiểm soát chặt *zero session/frame leakage*.

---

## Demo Showcase & Production Quickstart

![4-Cam Live MTMC HUD Showcase](./docs/assets/multicam_4cam_hud_showcase.jpg)

> **Live 4-Camera GPU Run (`configs/edge_multicam_gpu.yaml`):** `4×1280×720` (`YOLO11n_vn_v4` + `OSNet-AIN v3` + `cv-edge-sdk v0.2.1`), `66.04` agg FPS (with HUD snapshot rendering; `70.14` agg FPS headless over `480` frames), `110` global MTMC tracks (`G-*`), speed estimation, tripwire counts (`IN/OUT`), and temporal-voted VN plate overlays (`3,731.4 MiB` peak VRAM).

```bash
# 1. Live 4-Cam GPU MTMC Showcase (save 2x2 HUD snapshot)
./ops/run_multicam_demo.sh configs/edge_multicam_gpu.yaml --max-batches 75 --snapshot-path docs/assets/multicam_4cam_hud_showcase.jpg

# 2. Production Docker Compose Stack (FastAPI /health /ready /metrics + Prometheus & Grafana)
GF_ADMIN_PASSWORD=change-me docker compose --profile cpu --profile observability -f ops/docker-compose.yml up -d
```

---

## Kiến trúc tổng quan (All-Nano Edge + Data-Centric Loop)

```mermaid
flowchart LR
    subgraph EDGE["Online Edge Pipeline (Profile A: GPU NVDEC+TRT | Profile B: CPU/NPU ONNX/OpenVINO)"]
        INGEST["MediaMTX RTSP / Clip Reader"] --> GATE["Motion Gate & Adaptive Stride"]
        GATE --> DET["Nano Vehicle Detector (YOLO11n / DEIMv2-Nano)"]
        DET --> TRK["Perspective-Aware Tracker (C-BIoU + NSA Kalman)"]
        TRK --> LAZY["Lazy Best-Zone LPR Trigger"]
        LAZY -->|"Quality Crop + Cooldown"| LPD["Nano 4-Corner LPD (LpD 1-line / LpV 2-line)"]
        LPD --> WARP["4-Corner Perspective Warp + 2-Line Split"]
        WARP --> OCR["Nano LPR OCR (CCT-XS / CRNN-Nano)"]
        OCR --> VOTE["Temporal Voting + VN Plate Regex"]
        TRK --> HOMO["Homography Speed & Lane/Violation Rules"]
        VOTE --> API["FastAPI REST/WS + Live UI / Rerun .rrd"]
        HOMO --> API
    end

    subgraph DATACENTRIC["Offline Data-Centric Loop (M1–M3)"]
        RAW["Google Drive VID_2107 / VID_1908 + Kaggle LPD/LPR"] --> AUDIT["QA + Hard-Case Miner (Disagreement / Track Break)"]
        AUDIT --> LABEL["Teacher-Student Pseudo-Label & Session-Split Registry"]
        LABEL --> FT["Fine-Tune Nano Models (Ablation Gate)"]
        FT -.-> DET
        FT -.-> LPD
        FT -.-> OCR
    end
```

---

## Nguồn Dataset thực tế (Đã kiểm kê tại M0)

| Nhóm dữ liệu | Nguồn xác nhận | Quy mô & Đặc điểm | Mục đích & Chính sách |
|---|---|---|---|
| **Video Giao thông VN (`VID_2107`)** | Google Drive Folder [`1XxIQckKnaxcQdNUlHv9-rkbWO4J6BZ9m`](https://drive.google.com/drive/folders/1XxIQckKnaxcQdNUlHv9-rkbWO4J6BZ9m) | 3 file `.mp4` (`20260721_101121.mp4` `5.7 GB`, `105650.mp4` `4.3 GB`, `113031.mp4` `4.3 GB` — tổng `14.3 GB`) | Fine-tune / Active Learning / Proxy Metrics / Live Demo (chia train/val/test theo **session/thời gian**, tải chọn lọc & cắt clip) |
| **Video Giao thông VN (`VID_1908`)** | Google Drive Folder [`1XUkgvEYWAj1IF3E6KHsvA9007_v01Ihc`](https://drive.google.com/drive/folders/1XUkgvEYWAj1IF3E6KHsvA9007_v01Ihc) | 4 file (`20260819_100801.mp4` `5.8 GB`, `104500.mp4` `5.6 GB`, `4K_..._IMG_0577.MOV` `2.0 GB`, `HD_..._IMG_0578.MOV` `1.1 GB` — tổng `14.5 GB`) | Khởi đầu nhanh M1 bằng `HD_..._IMG_0578.MOV` (`1.1 GB`) & `4K_..._IMG_0577.MOV` (`2.0 GB`); tách hold-out benchmark không trùng session |
| **VN License Plate Detection (`LPD`)** | Kaggle [`duydieunguyen/licenseplates`](https://www.kaggle.com/datasets/duydieunguyen/licenseplates) | `~5,000` ảnh (`~1.01 GB`), nhãn Polygon 4 góc: `LpD` (1 dòng `~3,510`), `LpV` (2 dòng `~1,625`), chia 70/30 | Train & eval Nano 4-Corner LPD *(License Kaggle ghi `Unknown` → gắn nhãn `research/benchmark-only`, không phân phối lại weights thương mại nếu chưa rõ nguồn)* |
| **VN License Plate OCR (`LPR`)** | Kaggle [`wirqhuy/vietnamese-license-plate-ocr`](https://www.kaggle.com/datasets/wirqhuy/vietnamese-license-plate-ocr) | `10.97 MB`, License **`MIT`** | Train & eval Nano LPR OCR (Single-frame Exact Match / CER) và seed ngữ cảnh cho Temporal Voting |
| **VN Vehicle Detection (Domain VN)** | **Video `VID_2107`/`VID_1908` + Local `VisDrone2019-MOT`** *(Loại trừ bộ Kaggle bên thứ 3 kém chất lượng)* | **Offline Teacher-Student Distillation & Active Learning** ở **M2** trên clip thực tế; `VisDrone2019-MOT` làm anchor benchmark `TrackEval` | Chuẩn hóa 6 lớp chuẩn (`motorbike`, `car`, `bus`, `truck`, `bicycle`, `person`), tách train/val/test cứng theo session |

*(Chi tiết từng File ID, chính sách tải chọn lọc và chuẩn hóa xem tại [docs/03-DATASETS-AND-BENCHMARKS.md](./docs/03-DATASETS-AND-BENCHMARKS.md).)*

---

## Hướng dẫn Khởi chạy & Tái lập End-to-End (`M1–M23`)

> *Ghi chú: Toàn bộ các mốc **`M0–M23`** đã hoàn tất; xem nhật ký nghiệm thu chi tiết tại [`STATUS.md`](./STATUS.md) và Post-Mortem tại [`docs/06-POST-MORTEM-AND-CV-EDGE-SDK-EXTRACTION.md`](./docs/06-POST-MORTEM-AND-CV-EDGE-SDK-EXTRACTION.md).*

```bash
# M1: Tạo môi trường uv ghim Python 3.12 (tương thích RTX 5060 sm_120) & chạy cổng verify 7 lớp
uv sync --python 3.12 --extra gpu
./ops/verify.sh

# M2: Tải corpus Google Drive public, mine hard frames, teacher auto-label, fine-tune & ablation
.venv/bin/python -m traffic_vn.data_centric.fetch_datasets --profile m2-corpus --download-mode auto --delete-raw-after-slice
.venv/bin/python -m traffic_vn.data_centric.hard_case_miner --max-train 1200 --max-val 300
.venv/bin/python -m traffic_vn.data_centric.teacher_labeler --weights models/yolo11l.pt --imgsz 1280
.venv/bin/python -m traffic_vn.data_centric.qa_gate --all --require-m2
.venv/bin/python -m traffic_vn.data_centric.train_vehicle --config configs/train/yolo11n_vn_e1.yaml
.venv/bin/python eval/bench_m2_ablation.py

# M3: Train 4-Corner Nano LPD + Nano OCR, kiểm tra parity & chạy ablation/cascade LPR
.venv/bin/python -m traffic_vn.data_centric.train_lpd --config configs/train/lpd_pose_yolo11n.yaml
.venv/bin/python -m traffic_vn.data_centric.train_ocr --config configs/train/ocr_crnn_nano.yaml
.venv/bin/python eval/check_lpd_parity.py && .venv/bin/python eval/check_ocr_parity.py
.venv/bin/python eval/bench_m3_lpr.py

# M4: Benchmark Homography Speed (Synthetic GT + 4-Clip VN Replay)
.venv/bin/python -m eval.bench_m4_analytics

# M5: Export TensorRT 10.16 FP16/INT8 (kèm Precision Gate CV_MODEL_004) & OpenVINO IR + Soak Test
.venv/bin/python ops/export_nano.py --target all
.venv/bin/python -m eval.bench_edge_profiles

# M5 Live Demo: Khởi chạy Edge Pipeline + FastAPI REST/WebSocket Live HUD Dashboard (http://127.0.0.1:8000/)
./ops/run_demo.sh configs/edge_nano_gpu.yaml data/prepared/vn_clips/vid1908_img0578_val_01.mp4

# M6: Nghiệm thu toàn trình E2E trên cả 4 clip VID_2107 / VID_1908 (GPU TRT FP16 & CPU OpenVINO)
.venv/bin/python -m eval.verify_m6_e2e

# M7–M10: Nâng cấp V2/V3 Detector, Rust PyO3 Tracker & All-Nano Re-ID / MTMC
.venv/bin/python -m eval.bench_v2_upgrade
.venv/bin/python -m eval.bench_m9_reid_mtmc
.venv/bin/python -m eval.bench_v3_upgrade

# M11 (Wave 3): NanoPlateCRNNv2 OCR + CPU/OpenVINO 480x832 + Live 4-Cam MTMC & Dashboard
.venv/bin/python -m eval.bench_m11_wave3
./ops/run_multicam_demo.sh configs/edge_multicam_gpu.yaml
# Live Multi-Cam routes: /api/v1/cameras, /api/v1/grid.mjpeg, /api/v1/cameras/{cam_id}/stream.mjpeg, /api/v1/calibration/validate

# M15–M16: Benchmark Re-ID & MTMC thực tế (VeRi-776 & CityFlow S02)
.venv/bin/python -m eval.bench_veri776_reid
.venv/bin/python -m eval.bench_cityflow_mtmc

# M17 (Wave 4): Containerized CPU/GPU API + MediaMTX + Prometheus/Grafana Observability
GF_ADMIN_PASSWORD=change-me docker compose --profile cpu --profile observability -f ops/docker-compose.yml config
# FastAPI probes & metrics: GET /health (liveness), GET /ready (503 on shutdown/WAL error), GET /metrics (Prometheus)
```

---

## Tóm tắt Kết quả Thực đo (`M1–M23`)

| Phân hệ / Milestone | Chỉ số cốt lõi (Số đo thực trên phần cứng đích) | Báo cáo đối chứng |
|---|---|---|
| **M2 Vehicle Det (`YOLO11n_vn_e1`)** | VN Silver Val `mAP50`: `0.3533 -> 0.4938` (`+14.05 pt`); `motorbike`: **`0.3541 -> 0.6719`** (`+31.78 pt`); `10.17 MiB` ONNX (`2.64M` params) | [M2_detector_ablation.json](./eval/results/M2_detector_ablation.json) |
| **M2 Tracking (`Perspective C-BIoU+NSA`)** | `VisDrone 10 FPS HOTA`: `17.65% -> 19.82%` (`E1`), giảm VN Proxy Frag & Ghost trên cả 4 clip | [M2_tracker_ablation.json](./eval/results/M2_tracker_ablation.json) |
| **M3 4-Corner LPD + Nano OCR Voting** | `LPD mAP50 = 0.9844` (`2.68M`); Tilt `±25°` OCR **`0.3000 -> 0.5800`** (`+28.0 pt`); Voting `VN-Regex = 0.9920`; Lazy LPR giảm `95.95–99.54%` | [M3_lpd_ablation.json](./eval/results/M3_lpd_ablation.json) · [M3_lpr_ablation.json](./eval/results/M3_lpr_ablation.json) |
| **M4 Homography Speed & Violation FSM** | Synthetic GT (`10/15/30 FPS`, jitter `±1.5px`): `MAE = 0.207 km/h`; Far-field guard chặn `30/30` (0 tốc độ ảo `> 160 km/h`); FSM `P=1.0, R=1.0` | [M4_speed_and_fsm_synthetic_eval.json](./eval/results/M4_speed_and_fsm_synthetic_eval.json) · [M4_vn_analytics_replay.json](./eval/results/M4_vn_analytics_replay.json) |
| **M5 Edge Profiles & 1,800-Frame Soak** | GPU (`NVDEC+TRT FP16`): `55.88–84.71 FPS` (`19.35 MiB` engines); CPU (`OpenVINO+Stride=3+MotionGate`): `60.95–80.61 FPS`; Soak `1,800` frames **`0.0 MiB` RSS/VRAM drift** | [M5_edge_profiles_benchmark.json](./eval/results/M5_edge_profiles_benchmark.json) · [M5_soak_test.json](./eval/results/M5_soak_test.json) |
| **M6 Full 4-Clip E2E (`VID_2107` & `VID_1908`)** | **`8/8` runs PASS** (4 clips × GPU `48.00–83.91 FPS` & CPU `43.65–180.80 FPS`); SQLite WAL + FastAPI REST/WS JPEG + Rerun `.rrd` (`4.4–5.4 MiB/clip`) | [M6_e2e_verification.json](./eval/results/M6_e2e_verification.json) |
| **M7 (`V2` + Rust Tracker + Async LPR)** | Silver Val `mAP50: 0.5167 -> 0.5968`; VisDrone `HOTA=37.79%`; Rust `15.9x` (`0.1617 ms/f`, `100%` parity); `1-Stream` `69.71 FPS` / `stride=2` `90.54 FPS`; `4-Stream B=4` `76.87` agg FPS | [M7_v2_upgrade_benchmark.json](./eval/results/M7_v2_upgrade_benchmark.json) |
| **M8 (`Wave 0` GPU Zero-Sync & OpenVINO `384×640`)** | `runtime_020_045 mAP50: 0.5137 -> 0.5507`; VisDrone `HOTA=38.82%`; `4-Stream B=4` `80.55` agg FPS (`-100 MiB` VRAM); CPU `img0578` `118.51 FPS` (`-53.2%` RSS) | [M8_wave0_optimization_benchmark.json](./eval/results/M8_wave0_optimization_benchmark.json) · [M8_wave0_cpu_benchmark.json](./eval/results/M8_wave0_cpu_benchmark.json) |
| **M9 (`Wave 1` All-Nano Re-ID & LPR-Fused MTMC)** | `OSNetAinDualPart` (`1.16M` ONNX params, `val_rank1=0.9500`); Rust Gallery `12.32× @ 1k` & `20.35× @ 10k`; Synthehicle Offline `IDF1=0.4487 / HOTA=0.3707` & Online `IDF1=0.3708 / HOTA=0.3348`; VN Handover Recall `0.8889 -> 0.9722` & `0/5` clone false merges | [M9_reid_train_and_parity.json](./eval/results/M9_reid_train_and_parity.json) · [M9_reid_mtmc_benchmark.json](./eval/results/M9_reid_mtmc_benchmark.json) |
| **M10 (`Wave 2` `YOLO11n_vn_v3` Dual-Teacher WBF)** | `eval_010_070` TRT `mAP50: 0.5977 -> 0.6220`, `runtime_020_045` `0.5507 -> 0.5817`, 4-gate parity `all_passed=true`; VisDrone `HOTA=38.30%`; `4-Stream B=4` `99.22` agg FPS (`4–6` plates/stream); CPU `165.06 FPS` | [M10_v3_detector_benchmark.json](./eval/results/M10_v3_detector_benchmark.json) · [M10_v3_detector_parity.json](./eval/results/M10_v3_detector_parity.json) |
| **M11 (`Wave 3` `NanoPlateCRNNv2`, `OV 480×832` & Live 4-Cam MTMC)** | OCR v2 (`1.92M`): Static Val (split chọn checkpoint) `0.6811 -> 0.7152`, `H>=20 0.7482 -> 0.7796`, `±25° 0.5800 -> 0.6360` (`TRT IEEE FP32` `all_passed=true`); OV `480×832` `bicycle AP50 0.0297 -> 0.1561` & `63.19–107.09 FPS`; 4-Cam Live MTMC **`93.99` agg FPS** (`152` global tracks, `8` plates, `2,892.3 MiB` VRAM, Dashboard 2×2 grid + Calibration API) | [M11_ocr_v2_ablation.json](./eval/results/M11_ocr_v2_ablation.json) · [M11_ocr_v2_parity.json](./eval/results/M11_ocr_v2_parity.json) · [M11_cpu_and_ov_tuning.json](./eval/results/M11_cpu_and_ov_tuning.json) · [M11_multicam_live_e2e.json](./eval/results/M11_multicam_live_e2e.json) |
| **M12–M14 (`Waves 1–3c` Security, `YOLO11n_vn_v4` Gold-Val, `OSNet v2`)** | `YOLO11n_vn_v4` `TRT FP16 mAP50=0.6232` trên Gold-Val (**điểm validation**: cũng là split early-stopping), `-83.1%` nested `motorbike`; `OSNet-AIN v2` margin `0.2947 -> 0.6821` (`2.31×`); `6`-pt homography `4/4` cams; promoted `v4` + `OSNet v2` | [m14_v4_gold_val_ablation.json](./eval/results/m14_v4_gold_val_ablation.json) · [m14_v4_export_and_promotion.json](./eval/results/m14_v4_export_and_promotion.json) |
| **M15 (`VeRi-776` 19-Cam Re-ID)** | `OSNet-AIN v2` (không train trên ảnh VeRi; teacher RKD train trên VeRi-776) `Rank-1: 0.3385 -> 0.3629`, `margin: 0.1138 -> 0.2184` (`1.92×`); `TRT FP16`: `1.74–1.86 ms/crop` | [m15_veri776_real_reid_benchmark.json](./eval/results/m15_veri776_real_reid_benchmark.json) |
| **M16 (`CityFlow S02` 4-Cam MTMC)** | `OSNet-AIN v2` Online MTMC `IDF1: 0.1549 -> 0.2383` (`+8.34 pt`), `HOTA: 0.1246 -> 0.2025` (`+7.79 pt`), `AssA: 0.0956 -> 0.2502` (`2.62×`) | [m16_cityflow_s02_mtmc_benchmark.json](./eval/results/m16_cityflow_s02_mtmc_benchmark.json) |
| **M17 (`Wave 4` Packaging & Observability)** | Explicit per-stage precision (`ocr_backend: trt_fp32`), `_BaseSdkVectorGallery`, FastAPI `lifespan`, `/ready`, Prometheus `/metrics`, `API Key` HUD, CPU/GPU Dockerfiles + hardened Compose | [STATUS.md](./STATUS.md) · [ops/docker-compose.yml](./ops/docker-compose.yml) |
| **M18–M23 (`OSNet-AIN v3` + `CityFlow S02` MTMC + Live Showcase)** | Joint `VeRi-776/image_train` + VN (`1.16M`): VN Val `0.8409`, VeRi-776 **in-domain `Rank-1 0.6925` (`mAP 0.3721`)**, CityFlow `S02` Dual `4.0m+60px` + `hflip TTA` **`Online IDF1=0.2993 / HOTA=0.2409`**, **`Offline IDF1=0.2924`** (đo lại tại `372d4d4`, thay cho ~~`0.2968 / 0.2381 / 0.2910`~~; ngưỡng tune trên GT `S02`; không TTA hiện cho `IDF1` cao hơn một chút, xem [§2.30](./STATUS.md#230-phase-b-gpu-cityflow-s02-đo-lại-nvdec-ring-labeling-pack-2026-12-16)), 4-Cam GPU E2E **`70.14` agg FPS** (`66.04` agg FPS w/ 2×2 HUD), Docker CPU container verified | [m18_osnet_v3_veri776_benchmark.json](./eval/results/m18_osnet_v3_veri776_benchmark.json) · [m22_cityflow_s02_dual_filter_tta_ablation.json](./eval/results/m22_cityflow_s02_dual_filter_tta_ablation.json) · [Showcase](./docs/assets/multicam_4cam_hud_showcase.jpg) |
| **32-Cam Realtime Edge Scaling (`Waves 1–3`)** | `4×8` shards (`yolo11n_vn_v4_b16_fp16io.fp16.engine`), NVDEC NV12 Triton + TRT FP16-I/O CUDA Graphs + GPU Zero-Copy Re-ID + `PyRustMultiCamEngine` Rayon + unified cross-shard MTMC + 30 Hz Canvas WS, `stride=2`, LPR tắt: 32 cảnh thực **end-to-end wall-clock `31.54 FPS/cam`** (`1,009.23` agg, `28.537s`) · steady (chỉ `process_batch`, không gồm chờ ingest) `39.84/cam` (`1,274.78` agg). Stress `220 obj/cam` bằng box tổng hợp (`~6,842` tracks): **end-to-end `21.11 FPS/cam`** (`675.43` agg) · steady `31.01/cam` (`992.25` agg). **`3,008–3,151 MiB` VRAM** | [wave3_stress_32cam_rtx5060.json](./eval/results/wave3_stress_32cam_rtx5060.json) |

---

## Giới hạn của các số đo

Chi tiết và lệnh tái lập: [`STATUS.md` §2.29](./STATUS.md#229-kiểm-định-tính-hợp-lệ-của-các-số-đo-evaluation-validity-audit-2026-12-16).

- **Detector `mAP50 = 0.6232`** là điểm validation: Gold-Val trùng byte-for-byte với split dùng để early-stop `v4`, và `8,806 / 8,862` box của nó là box do teacher sinh ra, giữ nguyên. Chưa có tập test detector VN held-out.
- **OCR exact match** đo trên split đã dùng để chọn checkpoint. Với biển số không xuất hiện trong train (`n=1,142`), model production đạt `0.6988` (toàn split: `0.7128`, CPU, beam-10).
- **VeRi-776 `Rank-1 0.6925`** là kết quả in-domain (`OSNet v3` có train trên VeRi-776 train), không phải zero-shot.
- **CityFlow `S02`**: bộ lọc `60 px` suy ra từ GT của chính `S02`, nên các số đã lọc là tune trên tập báo cáo.
- **32-cam FPS**: số "steady" không gồm thời gian chờ ingest; số end-to-end là `31.54 FPS/cam` (cảnh thực) và `21.11 FPS/cam` (stress bằng box tổng hợp).
- **Độ chính xác biển số end-to-end chưa được đo**: chưa có ground truth theo track trên clip VN. Các số "confirmed plates" là số đếm.

---

## License

Mã nguồn của repo này (`src/`, `eval/`, `ops/`, `tests/`, `configs/`) được phát hành theo giấy phép **MIT** — xem [`LICENSE`](./LICENSE) và [ADR-004](./docs/adr/ADR-004-license-boundary-and-standalone-repo.md) (ranh giới bản quyền). Giấy phép MIT **không bao phủ** các thành phần sau:

- **Dataset:** license của từng nguồn được ghi trong [`configs/datasets/registry.yaml`](./configs/datasets/registry.yaml). `duydieunguyen/licenseplates` (LPD) ghi `Unknown` trên Kaggle và được gắn `research/benchmark-only`; `wirqhuy/vietnamese-license-plate-ocr` (LPR) là `MIT`. Dữ liệu không được commit vào repo (`data/` bị gitignore).
- **Media và footage:** ảnh trong `docs/assets/` (hiện có `multicam_4cam_hud_showcase.jpg`) và mọi footage dẫn xuất từ các video hiện trường nội bộ `VID_2107`/`VID_1908` (`registry.yaml`: `Internal Field Video (User Provided)`) không thuộc giấy phép MIT. Ảnh showcase chứa dữ liệu cá nhân (biển số đọc được, người đi đường) và license của nó chưa được xác lập.
- **Trọng số mô hình:** `models/` bị gitignore, repo không phân phối trọng số. Trọng số LPD (`lpd_pose_4corner*.onnx`) được train trên `duydieunguyen/licenseplates` nên mang phạm vi `research/benchmark-only` của dataset đó. Theo [`STATUS.md`](./STATUS.md) (§1 M2/M15/M18, §2.12, §2.20), detector xe `YOLO11n_vn_*` được train trên pseudo-label do teacher `YOLO11l`/`YOLO11x` (Ultralytics, `AGPL-3.0`) sinh ra cùng ảnh VisDrone, COCO và các video hiện trường nội bộ `VID_2107`/`VID_1908` (license không phải MIT); Re-ID `OSNet-AIN` v1/v2 được train bằng RKD từ teacher `resnet34_veri776` (train trên VeRi-776), `v3` được train trên `VeRi-776/image_train` và các tracklet từ video hiện trường nội bộ; `registry.yaml` không có mục nào ghi phạm vi sử dụng cho mục đích train của các nguồn đó (VisDrone chỉ có mục anchor đánh giá, COCO và VeRi-776 không có mục; hai mục video hiện trường chỉ ghi `Internal Field Video (User Provided)`), nên license của các trọng số này **chưa được xác lập**.
- **`ultralytics` (`AGPL-3.0`):** chỉ là extra tùy chọn `gpu` trong `pyproject.toml` (extra `cpu` và `ops/Dockerfile.cpu` không cài). Chỉ 5 module offline/parity import nó: `detectors/yolo_adapter.py`, `data_centric/{teacher_labeler,train_vehicle,train_lpd}.py`, `lpr/lpd_yolo_adapter.py` (quy tắc `TID251` của `ruff` cùng `tests/unit/test_import_boundaries.py` chặn import trực tiếp ở các module khác). Một số script `eval/` chạm tới chúng gián tiếp: `eval/check_lpd_parity.py` import `lpd_yolo_adapter`; `eval/bench_visdrone_b0.py`, `eval/check_detector_parity.py` và `eval/proxy_metrics.py` import `yolo_adapter`, còn `eval/bench_m3_lpr.py` import `eval.check_detector_parity`. Runtime suy luận dùng `ONNX`/`TensorRT`/`OpenVINO` qua `BaseDetector`. Lưu ý `ops/Dockerfile.gpu` cài `--extra gpu`, nên image GPU vẫn chứa gói `ultralytics` dù runtime không import.

---

## Mục lục tài liệu dự án

| Tài liệu | Nội dung chính |
|---|---|
| **[STATUS.md](./STATUS.md)** | Tiến độ milestone `M0–M23` và **Benchmark Ledger** (tuyệt đối chỉ ghi số đo thật từ script sau khi chạy) |
| **[LESSONS.md](./LESSONS.md)** | Bài học kỹ thuật kế thừa (`Pre-Code Research`) tách riêng khỏi nhật ký sự cố thực thi (`Post-Execution Incidents`) |
| **[01 — PRD & Scope](./docs/01-PRD-AND-SCOPE.md)** | Bài toán giao thông VN, Personas, Goals/Non-Goals, KPIs định lượng & lộ trình `M0–M6` |
| **[02 — System Architecture](./docs/02-ARCHITECTURE.md)** | Kiến trúc **All-Nano Edge Cascade** (GPU TRT & CPU/NPU OpenVINO/ONNX) + Data-Centric Active Learning loop |
| **[03 — Datasets & Benchmarks](./docs/03-DATASETS-AND-BENCHMARKS.md)** | Kiểm kê `VID_2107`/`VID_1908` Drive IDs, Kaggle LPD/LPR/Vehicles, chống rò rỉ dữ liệu & VN Proxy Metrics |
| **[04 — Algorithms & Nano Models](./docs/04-ALGORITHMS-AND-NANO-MODELS.md)** | Thiết kế toán học & mô hình: `YOLO11n`/`DEIMv2-Nano`, Perspective `C-BIoU + NSA Kalman`, 4-Corner LPD + Warp, `CCT-XS`/`CRNN-Nano` + Temporal Voting, Homography Speed |
| **[05 — Edge Optimization & Error Conventions](./docs/05-EDGE-OPTIMIZATION-AND-ERROR-CONVENTIONS.md)** | Tối ưu GPU (`TRT FP16/INT8`) vs CPU/NPU (`ONNX/OpenVINO` + Adaptive Stride), mã lỗi `CV_*`, JSON log & Runbooks |
| **[M1 Spec — Env, Data QA & Nano Baseline](./docs/superpowers/specs/2026-12-10-m1-env-data-qa-and-nano-baseline-design.md)** | Đặc tả triển khai chi tiết Milestone `M1` (đã hoàn thành): `uv` `3.12`, Drive/Kaggle QA, `BaseDetector`, `BaselineByteTrack`, `Proxy Metrics` & `VisDrone B0` |
| **[M2 Spec — Data-Centric FT & Perspective Tracker](./docs/superpowers/specs/2026-12-10-m2-data-centric-nano-ft-and-perspective-tracker-design.md)** | Đặc tả triển khai Milestone `M2` (đã hoàn thành): Public Drive HTTP ingest, `Hard-Case Miner`, Teacher-Student `YOLO11n` FT (`E1`), `Apache-2.0` ONNX contract & `Perspective C-BIoU + NSA` |
| **[M3 Spec — 4-Corner LPD, Warp & Nano OCR](./docs/superpowers/specs/2026-12-10-m3-4corner-lpd-warp-nano-ocr-voting-design.md)** | Đặc tả triển khai Milestone `M3` (đã hoàn thành): `YOLO11n-pose` 4-Corner LPD, Perspective Warp + 2-Line Split, `NanoPlateCRNN` 1.47M clean runtime, Lazy Trigger & Temporal Voting |
| **[M4 Spec — Homography Speed, Flow & Violation FSM](./docs/superpowers/specs/2026-12-10-m4-homography-speed-flow-and-violation-fsm-design.md)** | Đặc tả triển khai Milestone `M4` (đã hoàn thành): Hiệu chuẩn $H$, Jacobian Far-Field Guard, Sliding-Window Median Speed, Line Crossing & Anti-FA FSM |
| **[M5 Spec — Dual-Profile Edge Runtime (`TRT` / `OpenVINO` / API / Rerun)](./docs/superpowers/specs/2026-12-10-m5-edge-runtime-trt-openvino-api-and-rerun-design.md)** | Đặc tả triển khai Milestone `M5` (đã hoàn thành): `TensorRunner`, `TRT FP16/INT8` (`CV_MODEL_004`), `OpenVINO`, `NVDEC`, `MotionGate`, `Adaptive Stride`, WAL, FastAPI & Rerun `.rrd` |
| **[M6 Spec & Post-Mortem (`06`)](./docs/06-POST-MORTEM-AND-CV-EDGE-SDK-EXTRACTION.md)** | Đặc tả [M6 Spec](./docs/superpowers/specs/2026-12-10-m6-e2e-verification-post-mortem-and-sdk-extraction-design.md), Tổng kết Post-Mortem Audit `M0–M6` & Danh mục trích xuất **`cv-edge-sdk`** (Shared Phase) |

### Architecture Decision Records (ADRs)

- **[ADR-001](./docs/adr/ADR-001-all-nano-edge-cascade-and-lazy-lpr.md):** Ràng buộc **All-Nano Edge Cascade**, Lazy Best-Zone LPR Trigger và chiến lược chạy CPU/NPU
- **[ADR-002](./docs/adr/ADR-002-4corner-plate-rectification-and-temporal-voting.md):** 4-Corner Plate Rectification (`LpD`/`LpV`) + OCR Temporal Voting + VN Regex Grammar
- **[ADR-003](./docs/adr/ADR-003-data-centric-active-learning-and-proxy-metrics.md):** Quy trình Data-Centric Active Learning, chống rò rỉ theo session và VN Traffic Proxy Metrics
- **[ADR-004](./docs/adr/ADR-004-license-boundary-and-standalone-repo.md):** Ranh giới bản quyền (`AGPL-3.0` / Kaggle `Unknown` vs `MIT`/`Apache-2.0`), không Monolith VMS & chuẩn bị tách `cv-edge-sdk`
