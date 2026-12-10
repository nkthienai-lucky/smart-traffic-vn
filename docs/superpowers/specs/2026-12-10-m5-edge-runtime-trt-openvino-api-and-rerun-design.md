# M5 Design Spec — Dual-Profile Edge Runtime (`TensorRT FP16/INT8` + `OpenVINO/ORT`), Adaptive Stride, Motion Gate, `MediaMTX`, SQLite WAL, FastAPI Web UI & `Rerun .rrd` (`smart-traffic-vn`)

- **Ngày lập:** `2026-12-10` *(Đã cập nhật đầy đủ theo Adversarial Spec Audit: `5 Critical`, `7 Major`, `4 Minor`)*
- **Trạng thái:** `Spec Ready (7-Layer Guardrails & Audited)`
- **Phạm vi Milestone:** `M5` — Đóng gói & tối ưu hóa đường chạy thực tế trên Edge cho cả **Profile A (Edge GPU `RTX 5060 sm_120`: NVDEC + TensorRT 10.x FP16 / Precision-Gated INT8)** và **Profile B (Edge CPU/NPU `i7-10700`: OpenVINO / ONNX Runtime + Adaptive Detect Stride + Motion Gate)**, kết hợp hạ tầng streaming `MediaMTX`, lưu trữ **SQLite WAL**, API/WebSocket **FastAPI Live Dashboard**, xuất replay **`Rerun .rrd`**, và kiểm chứng độ bền **soak test 1,800 frames**.

---

## 1. Tài sản đầu vào & Thiết kế `TensorRunner` (`Zero Duplication`)

### 1.1. Model ONNX All-Nano đầu vào (`Static Batch = 1`)
1. `models/yolo11n_vn_e1.onnx`: input `(1, 3, 640, 640)` -> output `(1, 10, 8400)` (`2,640,308` params, `10.17 MiB`).
2. `models/lpd_pose_4corner.onnx`: input `(1, 3, 416, 416)` -> output `(1, 18, 3549)` (`2,683,116` params, `10.35 MiB`).
3. `models/lpr_ocr_nano.onnx`: input `(1, 3, 40, 160)` -> output `(1, 40, 38)` (`1,473,269` params, `5.63 MiB`).

### 1.2. Hợp đồng `TensorRunner` (`src/traffic_vn/runtime/backends.py` + `trt_backend.py`)
- **`TensorRunner` (`Protocol`):**
  - `backend_name: str`, `input_name: str`, `output_name: str`
  - `input_shape: tuple[int | None, ...]`, `output_shape: tuple[int | None, ...]` *(mọi chiều động `<= 0` hoặc `str` được chuẩn hóa thành `None` — không bao giờ rò rỉ `-1`)*
  - `param_count: int | None` *(nếu `>= 0` dùng để kiểm tra ngân sách thay vì parse `.engine`/`.xml` bằng `onnx.load`)*
  - `infer(batch: np.ndarray) -> np.ndarray` *(kiểm tra `dtype=float32`, contiguous C-order, khớp `input_shape` tĩnh hoặc gán `set_input_shape` nếu động, trả mảng `float32`)*
- **3 Implementation:**
  1. `OnnxTensorRunner` (`backends.py`): bọc `create_onnx_session`, đọc `param_count` từ ONNX.
  2. `OpenVinoTensorRunner` (`backends.py`): dùng `openvino.Core().compile_model(model_path, "CPU")`, chuẩn hóa dim động sang `None`, kiểm tra file size / `.meta.json`.
  3. `TrtTensorRunner` (`trt_backend.py` — **module runtime duy nhất được phép import `tensorrt` và `torch`**): nạp `.engine` + đọc metadata sidecar `<engine>.meta.json` (`sha256`, `param_count`, `precision`), pre-allocate device buffers qua `torch.empty(..., device="cuda")` (zero `pycuda`), gắn `IExecutionContext.set_tensor_address` + `execute_async_v3(torch.cuda.current_stream().cuda_stream)`, hỗ trợ dynamic axis qua `context.set_input_shape(...)` khi cần. Lỗi nạp engine -> `AppError(CV_MODEL_001)`; lỗi thực thi GPU -> `AppError(CV_MODEL_002)`.
- **Factory Lazy-Import (`create_tensor_runner`):** Đặt trong `backends.py`, chỉ lazy-import `TrtTensorRunner` khi `backend in {"trt_fp16", "trt_int8"}` để CI `--extra cpu` (`no torch`, `no tensorrt`) hoàn toàn sạch.
- **Adapter Integration (`model_path: Path | str | None`, `runner: TensorRunner | None = None`):**
  - `OnnxNanoDetector.__init__`, `OnnxLpdPoseDetector.__init__`, `OnnxPlateOcr.__init__` cho phép truyền `runner`: khi `runner is not None`, **bỏ qua** `count_onnx_params` và `create_onnx_session` (tránh lỗi protobuf khi truyền `.engine`/`.xml`), đọc `param_count` / shapes trực tiếp từ `runner`, và vẫn giữ **100% pre/post-processing chuẩn**.

### 1.3. Cô lập Dependency & CPU-CI (`pyproject.toml`, `.gitignore`, `test_import_boundaries.py`)
- `pyproject.toml`: thêm `fastapi>=0.115.0`, `uvicorn[standard]>=0.32.0`, `websockets>=13.0`, `httpx>=0.27.0`, `rerun-sdk>=0.23.0,<1`, `openvino>=2024.6.0` vào `dependencies`; thêm `tensorrt-cu12>=10.8.0,<11` vào `[project.optional-dependencies] gpu`; bổ sung `"openvino"`, `"openvino.*"`, `"tensorrt"`, `"tensorrt.*"`, `"rerun"`, `"rerun.*"` vào `[[tool.mypy.overrides]] ignore_missing_imports = true`.
- `.gitignore`: bổ sung `*.db`, `*.db-wal`, `*.db-shm`, `*.sqlite*` bên cạnh `models/`, `runs/`, `*.engine`, `*.xml`, `*.bin`, `*.calib`, `*.rrd`.
- `tests/unit/test_import_boundaries.py`: đưa `"runtime/"` và `"api/"` vào `_FORBIDDEN_OFFLINE_TRAIN_CONSUMERS`; cấm `torch` và `tensorrt` ở mọi file trong `runtime/` và `api/` **ngoại trừ `src/traffic_vn/runtime/trt_backend.py`**.

---

## 2. Schemas & Cấu hình Edge (`src/traffic_vn/schemas.py`, `configs/edge_nano_*.yaml`)

Tất cả trường float đều dùng `FiniteFloat`, `FinitePositiveFloat`, `FiniteNonNegativeFloat` (`allow_inf_nan=False`):
- `EdgeRuntimeBackend = Literal["onnx_cuda", "onnx_cpu", "trt_fp16", "trt_int8", "openvino_cpu"]`
- `VideoIngestKind = Literal["opencv", "nvdec"]`
- `MotionGateConfig`:
  - `enabled: bool = True`
  - `downscale_width: Annotated[int, Field(ge=16)] = 160`, `downscale_height: Annotated[int, Field(ge=16)] = 90`
  - `pixel_diff_threshold: Annotated[int, Field(ge=1, le=255)] = 18`
  - `min_changed_ratio: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.004`
  - `hold_frames: NonNegativeInt = 8`
  - `max_skip_frames: PositiveInt = 15`
- `EdgeProfileConfig`:
  - `profile_name: str = Field(min_length=1)`
  - `backend: EdgeRuntimeBackend`
  - `ingest_kind: VideoIngestKind = "opencv"`
  - `target_width: PositiveInt | None = None`, `target_height: PositiveInt | None = None` *(`@model_validator`: hoặc cả hai `None`, hoặc cả hai `>= motion_gate.downscale` và chẵn khi `nvdec`)*
  - `detect_stride: PositiveInt = 1`
  - `run_lpr_on_detect_only: bool = True`
  - `motion_gate: MotionGateConfig`
  - `camera_config_path: str = Field(min_length=1)`
  - `vehicle_model_path: str = Field(min_length=1)`, `lpd_model_path: str = Field(min_length=1)`, `ocr_model_path: str = Field(min_length=1)`
  - `fallback_fp16_paths: dict[Literal["vehicle", "lpd", "ocr"], str] = Field(default_factory=dict)`
  - `precision_gate_report_path: str | None = None`
  - `db_path: str = Field(default="runs/edge_events.db", min_length=1)`
  - `telemetry_interval_frames: PositiveInt = 15`
  - `rerun_rrd_path: str | None = None`
  - `rerun_image_stride: PositiveInt = 2`
- `TelemetrySnapshot`:
  - `ts_iso: str = Field(min_length=1)`, `profile_name: str = Field(min_length=1)`, `backend: str = Field(min_length=1)`, `camera_id: str = Field(min_length=1)`
  - `frame_idx: NonNegativeInt`, `detector_runs: NonNegativeInt`, `motion_skipped_frames: NonNegativeInt`
  - `effective_fps: FiniteNonNegativeFloat`, `latency_p95_ms: FiniteNonNegativeFloat`
  - `active_tracks: NonNegativeInt`, `confirmed_plates: NonNegativeInt`, `total_violations: NonNegativeInt`
  - `peak_vram_mb: FiniteNonNegativeFloat`, `peak_rss_mb: FiniteNonNegativeFloat`
- `PrecisionGateRecord` & `PrecisionGateReport`:
  - `PrecisionGateRecord`: `stage: Literal["vehicle", "lpd", "ocr"]`, `metric_name: str`, `fp32_metric: FiniteFloat`, `fp16_metric: FiniteFloat | None = None`, `int8_metric: FiniteFloat`, `drop: FiniteFloat`, `max_allowed_drop: FinitePositiveFloat = 0.015`, `passed: bool`, `selected_backend: Literal["trt_int8", "trt_fp16"]`, `calibration_split: Literal["train"] = "train"`, `engine_size_mb: FinitePositiveFloat`, `onnx_path: str`, `engine_path: str`.
  - `PrecisionGateReport`: `schema_version: str = "1.0"`, `git_sha: str`, `created_at_iso: str`, `calibration_split: Literal["train"] = "train"`, `records: list[PrecisionGateRecord]`, `all_passed: bool`.

---

## 3. Thuật toán Chi tiết & Cách khắc phục Toàn bộ Cạm bẫy (`runtime/`, `ops/`, `api/`)

### 3.1. `ops/export_nano.py` — TRT `FP16`/`INT8`, Tiền xử lý Calibration Chuẩn & `CV_MODEL_004`
1. **Calibration đúng theo từng Stage (`train` split, không bao giờ đọc `val/test`):**
   - `vehicle`: `data/prepared/vn_vehicle_ft/images/train` -> `letterbox_square(..., 640)`, `[0, 1]` RGB NCHW float32.
   - `lpd`: `data/prepared/lpd/images/train` -> `letterbox_square(..., 416)`, `[0, 1]` RGB NCHW float32.
   - `ocr`: Đọc từ `data/prepared/lpr/manifest.json` (`split == "train"`), thực hiện **`rectify_lpr_crop_with_lpd` + `prepare_ocr_input_chw` (`[-1, 1]` normalization, `(3, 40, 160)`)** — trùng khớp tuyệt đối đường inference thực tế của `lpr_ocr_nano`.
   - Key file cache `.calib` theo `f"{onnx_sha256[:12]}_train_seed{seed}.calib"` và giữ tensor GPU calibration (`self._device_buf`) trên `self` suốt vòng đời `get_batch()`. Nếu ONNX có trục động, luôn gán `IOptimizationProfile`.
2. **`CV_MODEL_004` Precision Gate Nghiêm ngặt:**
   - Baseline cố định duy nhất là **`ONNX FP32`** trên `val` split tương ứng (đồng thời đo thêm `TRT FP16` để đối chiếu).
   - Kiểm tra `np.isfinite(fp32_metric) and np.isfinite(int8_metric)` (cấm `NaN` lọt cổng `NaN > 0.015 == False`), tính `drop = fp32_metric - int8_metric`.
   - Nếu `drop > 0.015`: đặt `passed = False`, `selected_backend = "trt_fp16"`, ghi log `CV_MODEL_004`. Khi `EdgeTrafficPipeline` khởi chạy với `backend == "trt_int8"` và nạp `precision_gate_report_path`, **từng stage riêng biệt (`vehicle` / `lpd` / `ocr`)** nào rớt cổng sẽ tự động fallback sang `fallback_fp16_paths[stage]`.
3. **OpenVINO IR:** `openvino.convert_model` -> `openvino.save_model(..., compress_to_fp16=False)`.

### 3.2. `Adaptive Detect Stride` an toàn trong Tracker (`perspective_tracker.py` & `baseline_bytetrack.py`)
- Sửa bug cốt lõi trong `predict_only(...)`: thêm tham số `*, is_stride_skip: bool = False` vào `TrackerProtocol`, `PerspectiveCBIoUTracker`, và `BaselineByteTrack`:
  - Khi **`is_stride_skip=True`** (frame nhảy bước theo `detect_stride > 1`): chỉ tiến Kalman `self._kf.predict(trk.mean, trk.cov, is_lost=False)`, tăng `trk.age_frames += 1`, **KHÔNG tăng `trk.time_since_update`** và **KHÔNG xóa track thử (`tentative`)**. Nhờ vậy track mới vẫn sống trọn qua các frame skip để đủ `min_consecutive_frames=3` ở frame detect tiếp theo, đồng thời các track đang xác nhận giữ `time_since_update == 0` để `TrafficAnalyticsEngine` nội suy tốc độ/vi phạm mượt ở đủ 15–30 FPS!
  - Khi **`is_stride_skip=False`** (nền tĩnh `not motion_open` hoặc mất detect thật): giữ nguyên cơ chế `time_since_update += 1` + `is_lost=True` để các track biến mất dần qua `lost_track_buffer_frames`.
- Trong `LazyLprTrigger.select_candidates`: thêm điều kiện `if tr.time_since_update > 0: continue`.
- Trong `LprCascade`: bổ sung `prune_stale_tracks(active_ids, cam_id=..., frame_id=...)` và gọi ở **MỌI frame** trong `EdgeTrafficPipeline` (kể cả khi `not motion_open` hoặc `not did_detect`) tránh rò track State.

### 3.3. `runtime/ingest.py` — `FFmpegVideoSource` an toàn Pipe & RTSP Reconnect (`CV_INGEST_001` / `CV_INGEST_002`)
- Mọi source URI đều đi qua `scrub_secrets()` trước khi lưu/log.
- Probe 1 lần kích thước `(orig_w, orig_h)` và `fps`; đóng cap probe ngay trước khi mở reader thật. Tính kích thước đầu ra `(out_w, out_h)` = `(target_width, target_height)` nếu có, hoặc `(orig_w, orig_h)` *(và truyền đồng bộ `(out_w, out_h)` vào `TrafficAnalyticsEngine` & `create_tracker(..., effective_fps=source.fps)`)*.
- `OpenCvVideoSource`: thực hiện `cv2.resize(frame, (out_w, out_h))` khi kích thước khác `(orig_w, orig_h)` — bảo đảm fallback `CV_INGEST_002` từ NVDEC luôn xuất đúng độ phân giải kỳ vọng.
- `FFmpegVideoSource`: dùng `-hwaccel cuda -i <src> [-vf scale=W:H] -f rawvideo -pix_fmt bgr24 -`, **đọc `stderr=PIPE` bất đồng bộ bằng daemon thread vào `deque(maxlen=32)` đã scrub secret** (chống deadlock 64 KiB pipe trên 1,800+ frame), xử lý đọc thiếu byte cuối EOF, và `close()` thực hiện `stdout.close() -> terminate() -> wait(3.0) -> kill() -> wait()`.
- Phân biệt file cục bộ (EOF dừng sạch) vs luồng `rtsp://`/`rtsps://`: nếu lỗi lúc mở hoặc rớt giữa luồng RTSP, log `CV_INGEST_001` và thử reconnect theo backoff mũ có jitter (`1s..30s`, giới hạn retry cấu hình được), hoặc khi khởi động NVDEC lỗi frame 0 -> log **`CV_INGEST_002`** và fallback ngay sang `OpenCvVideoSource`.

### 3.4. `SQLiteEventStore`, `RerunTrafficSink` & `FastAPI` Non-Blocking Dashboard
- **`SQLiteEventStore` (`runtime/storage.py`):**
  - Mở `sqlite3.connect(db_path, check_same_thread=False)` kết hợp `threading.RLock()` quanh các giao dịch ngắn (`PRAGMA journal_mode=WAL; synchronous=NORMAL; busy_timeout=5000`).
  - Ràng buộc `UNIQUE(camera_id, line_id, track_id, frame_idx, direction)` trên `flow_events` + `INSERT OR IGNORE`; `ON CONFLICT(event_id) DO UPDATE SET plate_text = COALESCE(violations.plate_text, excluded.plate_text)` trên `violations`; `apply_plate_updates` cập nhật `plate_text` khi LPR khóa muộn; `close()` gọi `PRAGMA wal_checkpoint(TRUNCATE)` và đóng kết nối.
- **`RerunTrafficSink` (`runtime/rerun_sink.py`):**
  - Dùng **`rr.RecordingStream(app_id)`** cục bộ theo instance (tuyệt đối không dùng `rr.init` global gây đụng độ giữa nhiều test), `rec.save(str(rrd_path))` (headless), `rec.set_time("frame", sequence=frame_idx)` + `rec.set_time("time_sec", duration=ts_ms/1000.0)`.
  - Ảnh khung hình thu nhỏ `<= 960px` và nén **`rr.Image(rgb).compress(jpeg_quality=75)`** theo chu kỳ `rerun_image_stride` (`>= 1`), cùng `rr.Boxes2D` và `rr.Scalars` -> giữ `.rrd` sau 1,800 frames gọn nhẹ, không phình RAM. Gọi `rec.disconnect()` khi `close()`.
- **`FastAPI` App (`src/traffic_vn/api/app.py`):**
  - Bọc truy vấn SQLite trong `try ... except sqlite3.Error`: phát log `CV_API_001` và trả **`503 Service Unavailable`**; `/health` đọc thật kết quả `PRAGMA journal_mode`; `/api/v1/telemetry` luôn `ORDER BY id DESC LIMIT ?` (mặc định `50`).
  - `/ws/live`: đọc từ hàng đợi non-blocking snapshot mới nhất (drop frame cũ), gửi qua `asyncio.wait_for(ws.send_json(...), timeout=1.0)` — khi client nghẽn/ngắt kết nối, bắt `TimeoutError | WebSocketDisconnect | RuntimeError`, đóng socket an toàn và ghi log `CV_API_001`.

---

## 4. Kế hoạch Triển khai & Exit Gate (`M5`)
1. `pyproject.toml`, `.gitignore`, `src/traffic_vn/schemas.py`, `src/traffic_vn/tracking/{perspective_tracker,baseline_bytetrack}.py`, `src/traffic_vn/lpr/{trigger,pipeline,lpd_onnx_adapter,ocr_onnx_adapter}.py`, `src/traffic_vn/detectors/onnx_adapter.py`, `tests/unit/test_import_boundaries.py`.
2. `src/traffic_vn/runtime/{__init__,backends,trt_backend,ingest,motion_gate,storage,rerun_sink,pipeline}.py`, `src/traffic_vn/api/{__init__,app}.py`, `configs/edge_nano_{gpu,cpu}.yaml`, `ops/{export_nano.py,mediamtx.yml,docker-compose.yml,run_demo.sh}`.
3. Unit + Integration tests: `tests/unit/{test_motion_gate_and_storage,test_api_and_runtime}.py`, `tests/integration/test_m5_smoke.py`. Commit sạch code trước khi xuất & chạy benchmark.
4. `ops/export_nano.py --target all` + `eval/bench_edge_profiles.py` -> ghi nhận `M5_precision_gate_int8.json`, `M5_edge_profiles_benchmark.json`, `M5_soak_test.json` (1,800 frames).
5. Cập nhật `STATUS.md` (Bảng `2.5` + Mục `2.10`) & `LESSONS.md`, `./ops/verify.sh` PASS, `tests/integration/` PASS, `qa_gate` PASS, `Adversarial Branch Auditor M5` PASS, merge & push `main`.
