# 02 — System Architecture (`smart-traffic-vn`)

> **Mục tiêu:** Thiết kế kiến trúc **All-Nano Edge Cascade** có thể chạy trơn tru trên cả **Edge GPU (`RTX 5060` / `Jetson`)** lẫn **Edge CPU / NPU (`ONNX Runtime` / `OpenVINO`)**, kết hợp vòng lặp **Data-Centric Active Learning** ngoại tuyến để liên tục nâng cấp độ chính xác trên video đường phố Việt Nam.

---

## 1. Kiến trúc Online Edge Pipeline (Chạy thời gian thực)

```mermaid
flowchart TB
    subgraph INPUT["1. Media & Frame Ingestion"]
        SRC["RTSP (MediaMTX) / Video Clip Reader"] --> DEC["Hardware NVDEC (GPU) hoặc OpenCV/FFmpeg CPU"]
        DEC --> MG["Motion Gate (bỏ qua frame nền tĩnh nếu không có chuyển động)"]
    end

    subgraph CORE["2. Core Vehicle Detection & Perspective Tracking"]
        MG -->|"Detect mỗi frame (GPU) hoặc mỗi k frame (CPU/NPU Adaptive Stride)"| DET["Nano Vehicle Detector (<=3M params)\nYOLO11n / DEIMv2-Nano via BaseDetector"]
        DET --> TRK["Perspective-Aware Tracker\nC-BIoU + NSA Kalman (chạy mọi frame, ~0.06 ms/frame)"]
        MG -.->|"Frame không chạy Detector"| TRK
    end

    subgraph LPR["3. Lazy LPR Cascade (Chỉ kích hoạt ở Best-Zone)"]
        TRK --> TRIG["Lazy Best-Zone Gate\n(ROI gần + Blur Check + Cooldown + Early-Exit Lock)"]
        TRIG -->|"Micro-batch crop xe"| LPD["Nano 4-Corner LPD\n(LpD 1-line / LpV 2-line + 4 corners)"]
        LPD --> WARP["4-Corner Homography Warp\n(+ Tách ghép 2 dòng nếu LpV)"]
        WARP --> OCR["Nano LPR OCR\n(CCT-XS / CRNN-Nano, <2M params)"]
        OCR --> VOTE["LPR Temporal Voting\n+ VN Plate Regex Validator"]
    end

    subgraph ANALYTICS["4. Homography Analytics & Output"]
        TRK --> HOMO["Ground-Plane Homography\n(Speed Sliding Median + Far-Field Guard)"]
        HOMO --> RULES["Bidirectional Counter & Violation FSM\n(Wrong-Lane / Overspeed / Illegal Stop)"]
        VOTE --> SQL["SQLite WAL Event Store"]
        RULES --> SQL
        SQL --> API["FastAPI REST/WS + Live HUD UI + Rerun .rrd"]
    end
```

### Tại sao kiến trúc này KHÔNG bị tụt về 0,2 FPS khi chạy trên CPU/NPU hay GPU nhỏ?
1. **Tầng nặng nhất là Detector chỉ giữ 1 model Nano (`<= 3M` tham số)** thay vì gọi song song nhiều model nặng.
2. **Adaptive Detect Stride cho CPU/NPU:** Ở chế độ CPU/NPU (`Profile B`), AI Detection không cần chạy đủ 30 lần/giây — chỉ cần chạy **5–10 FPS** (mỗi 3–6 frame); các frame ở giữa do `NSA Kalman + C-BIoU` nội suy với chi phí `< 0.1 ms` mà vẫn giữ mượt đường đi của xe.
3. **Lazy Best-Zone LPR Gate:** Khi chiếc xe đi qua khung hình trong 4–6 giây (~120–180 frame), hệ thống **không** chạy LPD+OCR cả 180 lần. Nó chỉ chờ xe vào vùng nhìn rõ biển số nhất (vùng gần camera, ảnh không nhòe) để lấy tối đa **3–7 ảnh chất lượng cao**, và **khóa kết quả sớm (Early-Exit)** ngay khi Temporal Voting đạt độ đồng thuận cao.

---

## 2. Hai Profile Triển khai Phần cứng (`Profile A` vs `Profile B`)

| Thành phần | **Profile A — Edge GPU (`RTX 5060` / `Jetson`)** | **Profile B — Edge CPU / NPU (`i7-10700` / `OpenVINO` / `RK3588` / `Hailo`)** |
|---|---|---|
| **Giải mã video** | `FFmpeg NVDEC` (GPU zero-copy ring buffer) | `FFmpeg / OpenCV` CPU (`1080p` hoặc `720p` resized) |
| **Motion Gate** | Tùy chọn (luôn chạy full rate khi nhiều xe) | Bật mặc định (`MOG2` / Frame-diff nhẹ) để bỏ qua lúc vắng xe |
| **Nhịp gọi Vehicle Det** | Mỗi frame (`15–30 FPS`) hoặc batch đa luồng | **Adaptive Stride** (`5–10 FPS` AI detect + `15–30 FPS` Kalman tracking) |
| **Runtime Inference** | `TensorRT 10.16 FP16` *(INT8 chỉ dùng nếu qua Precision Gate)* | `ONNX Runtime (CPU/CUDA)` hoặc `OpenVINO (INT8/FP16)` / NPU delegate |
| **LPR Micro-batching** | Batch `1..8` crop xe mỗi lần trigger | Lazy single/micro-batch với Early-Exit (`<= 5` lần OCR / track) |

---

## 3. Kiến trúc Offline Data-Centric Active Learning Loop

```mermaid
flowchart LR
    VID["Google Drive Raw Videos\n(VID_2107 & VID_1908)"] --> SPLIT["1. Session Splitter\n(Cắt clip & chia Train/Val/Test theo giờ quay, CẤM trộn frame)"]
    SPLIT --> BASE["2. Run Current Nano Pipeline\n(Zero-shot ở M1, FT ở M2+)"]
    BASE --> MINER["3. Hard-Case Miner\n- Xe mất track đột ngột (Track Break)\n- Độ tin cậy thấp (0.25..0.55)\n- OCR bất đồng giữa các frame (LPR Disagreement)"]
    MINER --> LABEL["4. Semi-Auto Labeling + Human QA\n(Teacher lớn offline gợi ý -> Người/Script kiểm duyệt -> Format chuẩn YOLO/Pose/OCR)"]
    LABEL --> REG["5. Versioned Dataset Registry\n(manifest + SHA256 + class taxonomy + split lock)"]
    KAG["Kaggle LPD & LPR\n(duydieunguyen/licenseplates + wirqhuy OCR)"] --> REG
    REG --> TRAIN["6. Fine-Tune All-Nano Models\n(Vehicle Det / 4-Corner LPD / LPR OCR)"]
    TRAIN --> GATE["7. Eval & Ablation Gate\n(VN Val + VisDrone + Proxy Metrics)"]
    GATE -->|"Đạt KPI"| EXPORT["Export ONNX / TRT / OpenVINO"]
    GATE -.->|"Không đạt -> phân tích lỗi"| MINER
```

---

## 4. Bố cục thư mục mã nguồn dự kiến (`M1–M6`)

Khi bắt đầu viết code ở `M1`, cấu trúc repo `smart-traffic-vn/` sẽ tuân thủ layout chuẩn sau:

```text
smart-traffic-vn/
├── configs/
│   ├── datasets/                 # Manifest YAML nguồn Drive/Kaggle & class taxonomy
│   ├── edge_nano_gpu.yaml        # Profile A: RTX 5060 NVDEC + TensorRT FP16
│   ├── edge_nano_cpu.yaml        # Profile B: CPU/NPU ONNX/OpenVINO + Adaptive Stride
│   └── cameras/                  # Calibration Homography, ROI & làn đường theo góc quay
├── docs/
│   ├── 01-PRD-AND-SCOPE.md
│   ├── 02-ARCHITECTURE.md
│   ├── 03-DATASETS-AND-BENCHMARKS.md
│   ├── 04-ALGORITHMS-AND-NANO-MODELS.md
│   ├── 05-EDGE-OPTIMIZATION-AND-ERROR-CONVENTIONS.md
│   └── adr/
├── eval/
│   ├── proxy_metrics.py          # Đo VN Proxy Metrics trên video không có GT
│   ├── eval_lpd_lpr.py           # Benchmark 4-Corner LPD & OCR Single vs Temporal Voting
│   ├── eval_speed_homography.py  # Kiểm chứng sai số đo tốc độ
│   ├── bench_edge_profiles.py    # Benchmark FPS/Latency/RAM/VRAM trên GPU & CPU
│   └── results/                  # Artifact JSON kết quả thật (không commit .mp4/.rrd lớn)
├── ops/
│   ├── export_nano.py            # Export ONNX (onnxslim) + TensorRT FP16/INT8 + OpenVINO IR
│   ├── docker-compose.yml        # MediaMTX + FastAPI UI (CPU infra)
│   └── run_demo.sh
├── src/traffic_vn/
│   ├── logging_utils.py          # JSON stdout logger, rate-limiter, secret scrubber (chuẩn P1)
│   ├── data_centric/             # Drive/Kaggle fetcher, session splitter, hard-case miner, dataset QA
│   ├── detectors/                # BaseDetector + Nano Vehicle Det adapters (ONNX/TRT/OpenVINO/YOLO)
│   ├── tracking/                 # Perspective-Aware C-BIoU + NSA Kalman + Adaptive Stride wrapper
│   ├── lpr/                      # Lazy Trigger, 4-Corner LPD, Perspective Warp, 2-Line Split, OCR, Temporal Voting, VN Regex
│   ├── analytics/                # Homography, Sliding-Median Speed, Bidirectional Counter, Violation FSM
│   ├── runtime/                  # Edge Pipeline Orchestrator (GPU Profile A & CPU/NPU Profile B)
│   └── api/                      # FastAPI REST/WS server, SQLite WAL store, Live Web Dashboard
├── tests/
│   ├── unit/                     # Kiểm thử từng module (không cần GPU/video lớn)
│   └── integration/              # Smoke test end-to-end trên clip mẫu thực tế
├── .gitignore
├── LESSONS.md
├── pyproject.toml
├── README.md
└── STATUS.md
```

---

## 5. Khả năng tái sử dụng cho `cv-edge-sdk` (Shared Phase sau Project 2)

Theo `AI-Engineer-CV-Roadmap/CONVENTIONS.md`, sau khi hoàn thành `smart-traffic-vn`, các thành phần trùng lặp thật sự giữa **Project 1 (`edge-mtmc-tracker`)** và **Project 2 (`smart-traffic-vn`)** sẽ được trích xuất thành thư viện Python nhẹ `cv-edge-sdk`:
1. `BaseDetector` & `RuntimeBackend` (`ONNX`, `TensorRT`, `OpenVINO`).
2. `C-BIoU + NSA Kalman` *(nâng cấp thêm `PerspectiveScaleHook` và `AdaptiveStride` từ Project 2)*.
3. `cv_logging` (chuẩn mã lỗi `CV_*`, JSON log 1 dòng, rate-limiting `10s`, credential scrubbing).
4. `MotionGate` & `FFmpegNVDECSource`.
