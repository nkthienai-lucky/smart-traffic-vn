# M1 Design Spec — Environment, Verified Data QA & All-Nano Baseline (`smart-traffic-vn`)

- **Ngày lập:** `2026-12-10` (Đã cập nhật theo Adversarial Audit `C1–C5`/`M1–M9`/`m1–m4` **và chuẩn hóa trọn vẹn 7-Layer Deterministic Guardrails**)
- **Trạng thái:** `Spec Ready (7-Layer Guardrails & Audited — Implementation Deferred Until User Go)`
- **Phạm vi Milestone:** `M1` — Dựng trước **Layer 6 + Layer 2 (`./ops/verify.sh` + CI + `ruff TID251` + `mypy --strict`)**, môi trường `uv` (`Python 3.12`), Tải & QA Bộ Dữ Liệu Đã Khóa (`VID_1908`/`VID_2107`, `duydieunguyen/licenseplates`, `wirqhuy/vietnamese-license-plate-ocr`), Giao Diện Detector/Tracker Chuẩn, All-Nano Budget Guard, Baseline `YOLO11n` Zero-Shot + ONNX Parity, `VN Traffic Proxy Metrics` & `VisDrone2019-MOT` `B0`.

---

## 1. Mục tiêu, Rollout Order & Ranh giới Phạm vi `M1`

### 1.1. Rollout Order (Tuân thủ 7-Layer Deterministic Guardrails)
Triển khai `M1` theo đúng thứ tự bắt buộc:
1. **Task 1 — Dựng Layer 6 + Layer 2 trước khi viết feature code:** Thiết lập `pyproject.toml`, `ruff` (`E/F/I/UP/B/SIM/TID251` import-boundary cấm `ultralytics` & `cv2.imshow`), `mypy --strict`, `./ops/verify.sh` (`< 30s`) và `.github/workflows/ci.yml` khớp 1-1.
2. **Task 2 — Dựng Layer 1 + Layer 5 (Shapes, Errors, Boundary Invariants):** `errors.py`, `schemas.py` (refinement types + validator), `logging_utils.py` (`scrub_secrets` đệ quy).
3. **Task 3 — Dựng Layer 3 (Property Tests `hypothesis` + Real-Fixture Contract Tests):** Song song cùng Data QA (`drive_ingest`, `kaggle_ingest`, `lpd_prepare`, `lpr_prepare`, `qa_gate`), `BaseDetector`/`BaselineByteTrack` & `eval/`.

### 1.2. Mục tiêu phải đạt (`M1 Exit Gate`)
1. **Dựng môi trường `uv` (`Python >=3.12,<3.13`)** tách biệt profile `--extra cpu` (CI nhanh `< 20s`, Edge CPU) và `--extra gpu` (`RTX 5060 Blackwell sm_120` CUDA 12.8+), kèm **Layer 2 (`ruff + TID251 + mypy --strict`)** và **Layer 6 (`./ops/verify.sh` + GitHub Actions CI)**.
2. **Chuẩn hóa Hạ tầng Core (`errors.py`, `schemas.py`, `logging_utils.py`)** đồng bộ với [05-EDGE-OPTIMIZATION-AND-ERROR-CONVENTIONS.md](../../05-EDGE-OPTIMIZATION-AND-ERROR-CONVENTIONS.md) và `AI-Engineer-CV-Roadmap/CONVENTIONS.md`.
3. **Tải chọn lọc & QA tự động toàn bộ dữ liệu M1** theo danh sách **đã khóa cứng**:
   - **Drive `VID_1908` M1 Smoke & Benchmark:** `HD_1.920 x 1.080_IMG_0578.MOV` (`1.1 GB`) và `4K_3.840 x 2.160_IMG_0577.MOV` (`2.0 GB`) -> tách clip theo cấp **tệp/session** (zero overlap, xử lý chuẩn `.MOV` VFR/rotation/metadata track).
   - **Kaggle LPD:** `duydieunguyen/licenseplates` (`~1.01 GB`) -> kiểm chứng toàn bộ ảnh, chuẩn hóa nhãn đa giác sang **4 góc CW `[TL, TR, BR, BL]`** + bbox YOLO-Pose (`LpD`, `LpV`), audit tỷ lệ lỗi.
   - **Kaggle LPR:** `wirqhuy/vietnamese-license-plate-ocr` (`10.97 MB`, `MIT`) -> kiểm chứng ảnh đọc được, từ điển ký tự, phân bố 1 dòng / 2 dòng & tỷ lệ khớp VN Regex, QA khử trùng lặp đa tín hiệu.
   - **Anchor Tracker Dataset:** Đọc từ `../edge-mtmc-tracker/data/prepared/visdrone_mot/val` (tương thích cấu trúc thực tế gồm 7 chuỗi `uav*` và nhãn chuẩn hóa `{1, 8, 13}`).
   - **Loại trừ tuyệt đối:** Không tải hay trộn các bộ dataset phương tiện giao thông Kaggle bên thứ 3 (`nqa112/...`, `duongtran1909/...`, v.v.).
4. **Dựng Baseline `B0` All-Nano & Đo số liệu thật đầu tiên:**
   - `YOLO11n` Zero-Shot (`~2.6M` params) bọc sau `BaseDetector` + xuất `ONNX` kiểm chứng parity + `ModelBudgetGuard` (`<= 3_000_000` params & `<= 12.5 MiB` FP32 ONNX hard cap).
   - `BaselineByteTrack` chạy per-class trên `{0..5}` ở cả chế độ **Native FPS** lẫn giả lập **`10 FPS` & `15 FPS`**.
   - Chạy `eval/proxy_metrics.py` trên clip thực tế `IMG_0578.MOV` & `IMG_0577.MOV` -> `eval/results/M1_vn_proxy_baseline.json`.
   - Chạy `eval/bench_visdrone_b0.py` trên `VisDrone2019-MOT-val` -> `eval/results/M1_visdrone_b0.json`.

### 1.3. Non-Goals trong `M1`
- Chưa fine-tune `YOLO11n` trên `VID_2107`/`VID_1908` hay sinh pseudo-labels Teacher-Student (thuộc **`M2`**).
- Chưa huấn luyện `4-Corner LPD` hay `LPR OCR` và chưa chạy `Temporal Voting` (thuộc **`M3`**).
- Chưa hiệu chuẩn `Homography` đo tốc độ hoặc luật vi phạm (thuộc **`M4`**).
- Chưa xuất `TensorRT FP16/INT8` engine hoặc `OpenVINO IR` và chưa dựng FastAPI Web UI / `MediaMTX` RTSP live server (thuộc **`M5`**).

---

## 2. Cấu hình Môi trường, Packaging & Layer 2 Static Analysis (`pyproject.toml`)

Thiết kế `pyproject.toml` tách bạch `cpu` (CI & Edge CPU nhẹ, không kéo 2.5 GB CUDA wheel) và `gpu` (`RTX 5060 sm_120`), đồng thời nhúng **Layer 2 (`ruff TID251` import-boundary + `mypy --strict`)** ngay trong file cấu hình gốc:

```toml
[build-system]
requires = ["hatchling>=1.25.0"]
build-backend = "hatchling.build"

[project]
name = "smart-traffic-vn"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = [
    "numpy>=2.0.0",
    "onnx>=1.17.0",
    "opencv-python-headless>=4.10.0",
    "pillow>=10.4.0",
    "imagehash>=4.3.1",
    "pydantic>=2.9.0",
    "pyyaml>=6.0.2",
    "scipy>=1.14.0",
]

[project.optional-dependencies]
cpu = [
    "onnxruntime>=1.20.0,<1.27.0",
]
gpu = [
    "torch>=2.7.0",
    "torchvision>=0.22.0",
    "onnxruntime-gpu>=1.20.0,<1.27.0",  # Bao gồm cả CPUExecutionProvider cho benchmark CPU trên máy GPU
    "onnxslim>=0.1.50",
    "nvidia-ml-py>=12.560.0",
    "trackeval",
    "ultralytics>=8.3.0",              # BỊ CẤM import ngoài detectors/yolo_adapter.py qua TID251
]

[dependency-groups]
dev = [
    "pytest>=8.3.0",
    "ruff>=0.8.0",
    "mypy>=1.14.0",
    "types-PyYAML>=6.0.12",
    "hypothesis>=6.120.0",
]

[tool.hatch.build.targets.wheel]
packages = ["src/traffic_vn"]

[tool.uv]
package = true
conflicts = [[{ extra = "cpu" }, { extra = "gpu" }]]
override-dependencies = ["opencv-python; sys_platform == 'never'"]

[tool.uv.sources]
torch = [{ index = "pytorch-cu128" }]
torchvision = [{ index = "pytorch-cu128" }]
trackeval = { git = "https://github.com/JonathonLuiten/TrackEval.git", rev = "12c8791b303e0a0b50f753af204249e622d0281a" }

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[tool.ruff]
target-version = "py312"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM", "TID251"]

[tool.ruff.lint.flake8-tidy-imports.banned-api]
"ultralytics".msg = "AGPL-3.0 boundary: import ultralytics ONLY inside src/traffic_vn/detectors/yolo_adapter.py; use BaseDetector elsewhere."
"cv2.imshow".msg = "Headless Edge runtime: cv2.imshow is banned; write debug artifacts to disk or Rerun."

[tool.ruff.lint.per-file-ignores]
"src/traffic_vn/detectors/yolo_adapter.py" = ["TID251"]

[tool.mypy]
python_version = "3.12"
strict = true
warn_unreachable = true
disallow_any_generics = true

[[tool.mypy.overrides]]
module = ["cv2", "cv2.*", "imagehash", "imagehash.*", "ultralytics", "ultralytics.*", "onnxruntime", "onnxruntime.*", "pynvml", "scipy.*", "trackeval.*"]
ignore_missing_imports = true

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src", "."]
markers = [
    "integration: live integration tests requiring downloaded clips/datasets",
]
```

- **Lưu ý quan trọng:**
  - Dùng `[tool.uv] conflicts = [[{ extra = "cpu" }, { extra = "gpu" }]]` để cấm tuyệt đối việc cài đè `onnxruntime` lên `onnxruntime-gpu` (trên máy phát triển `RTX 5060`, chạy `uv sync --python 3.12 --extra gpu`; trên GitHub Actions CI, chạy `uv sync --python 3.12 --extra cpu` chỉ mất `< 20s`).
  - Dùng `override-dependencies = ["opencv-python; sys_platform == 'never'"]` để ngăn `ultralytics` kéo `opencv-python` đè lên `opencv-python-headless`.
  - Bắt buộc cung cấp `eval/trackeval_shim.py` (`patch_numpy_aliases()` bổ sung `np.int`, `np.float`, `np.bool`, `np.object`, `np.str`) trước khi import `trackeval` trên `numpy>=2.0`.
  - **Luật import-boundary `TID251`** ép cơ học ranh giới `AGPL-3.0` (`ultralytics` chỉ được import trong `yolo_adapter.py`, kể cả `eval/check_detector_parity.py` cũng gọi `YOLO11nDetector` qua `yolo_adapter.py`).

---

## 3. Errors, Taxonomy, Schemas & Credential-Safe Logging (`src/traffic_vn/`)

### 3.1. Canonical Error Registry (`src/traffic_vn/errors.py`)
Định nghĩa `ErrorCode(StrEnum)`, `ERROR_META` và `AppError` (tương thích cấu trúc `edge-mtmc-tracker/common/errors.py`):
- `CV_INGEST_001`: Lỗi ingest RTSP/video/Drive/`gdrive` CLI hoặc Kaggle HTTP (`401`/`403`/timeout).
- `CV_MODEL_001`: Thiếu tệp `.onnx`/`.pt` hoặc sai schema đầu ra model.
- `CV_MODEL_005`: Vi phạm ngân sách **All-Nano** (`param_count > 3_000_000` hoặc `FP32 ONNX > 12.5 MiB`).
- `CV_TRACK_001`: Bounding box NaN/Inf hoặc không hợp lệ nạp vào tracker.
- `CV_DATA_001`: Rò rỉ `pHash`/`session_id`, trùng khoảng đệm thời gian, split rỗng, hoặc Kaggle slug ngoài allowlist đã khóa.

### 3.2. Canonical Taxonomy (`src/traffic_vn/data_centric/taxonomy.py`)
```python
CANONICAL_CLASSES: dict[int, str] = {
    0: "motorbike",
    1: "car",
    2: "bus",
    3: "truck",
    4: "bicycle",
    5: "person",
}

COCO_TO_CANONICAL: dict[int, int] = {
    3: 0,  # motorcycle -> motorbike
    2: 1,  # car -> car
    5: 2,  # bus -> bus
    7: 3,  # truck -> truck
    1: 4,  # bicycle -> bicycle
    0: 5,  # person -> person
}
```
- **Lưu ý về `VisDrone2019-MOT-val`:** Thư mục thực tế `../edge-mtmc-tracker/data/prepared/visdrone_mot/val` đã chuyển chuẩn MOTChallenge với **3 giá trị lớp**: `1` (8 lớp hợp lệ gộp thành `pedestrian` eval class), `8` (distractors `{7, 8, 11}` / `score=0`), và `13` (ignore regions `0`). Do đó `bench_visdrone_b0.py` **không** áp bảng raw VisDrone lên `prepared/val/gt/gt.txt`, mà lọc detection của `YOLO11n` về 6 lớp `CANONICAL_CLASSES` rồi chấm MOT **class-agnostic** bằng chuẩn `VisDroneMot2DBox` (IoA > 0.5 pruning ignore + distractor matching, khớp 100% giao thức Project 1).

### 3.3. Schemas & Layer 1 Refinement Types (`src/traffic_vn/schemas.py`)
`Pydantic v2` (`ConfigDict(extra="forbid")` cho config/manifest) dùng kiểu siết chặt để lỗi sai kiểu không thể biểu diễn được:
- **Refinement aliases:**
  - `CanonicalClassId = Literal[0, 1, 2, 3, 4, 5]`
  - `NormalizedCoord = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]`
  - `ConfScore = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]`
  - `FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]`
- **Models & `@model_validator(mode="after")`:**
  1. `Detection`: `xyxy: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]` (validator bắt buộc `x1 < x2` và `y1 < y2`), `conf: ConfScore`, `class_id: CanonicalClassId`, `class_name: Literal["motorbike", "car", "bus", "truck", "bicycle", "person"]` (khớp 1-1 với `class_id`).
  2. `TrackState`: `track_id: PositiveInt`, `frame_idx: NonNegativeInt`, `ts_ms: NonNegativeInt`, `xyxy: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]` (`x1 < x2, y1 < y2`), `conf: ConfScore`, `class_id: CanonicalClassId`, `age_frames: NonNegativeInt`, `time_since_update: NonNegativeInt`.
  3. `PlateCornerSample`: `image_relpath: str`, `split: Literal["train", "val", "test"]`, `plate_class: Literal["LpD", "LpV"]`, `bbox_xywh_norm: tuple[NormalizedCoord, NormalizedCoord, NormalizedCoord, NormalizedCoord]`, `corners_norm: tuple[tuple[NormalizedCoord, NormalizedCoord], tuple[NormalizedCoord, NormalizedCoord], tuple[NormalizedCoord, NormalizedCoord], tuple[NormalizedCoord, NormalizedCoord]]` (đúng 4 đỉnh CW `[TL, TR, BR, BL]`), `phash: str`.
  4. `LprCropSample`: `image_relpath`, `split`, `plate_text_raw`, `plate_text_norm`, `is_valid_vn_regex: bool`, `estimated_lines: Literal[1, 2]`, `aspect_ratio: PositiveFloat`, `sha256: str`, `phash16: str`, `dhash16: str`.
  5. `ClipManifestItem`: `clip_id`, `source_folder`, `source_file_id`, `source_filename`, `session_id`, `split: Literal["train", "val", "test"]`, `start_sec: NonNegativeFloat`, `duration_sec: PositiveFloat`, `fps: PositiveFloat`, `width: PositiveInt`, `height: PositiveInt`, `sha256: str`.
  6. `DatasetAuditReport` & `ProxyMetricsReport`: `schema_version = "1.0"`, `git_sha`, `created_at_iso`. (Trong M1, các trường LPR/Speed trong `ProxyMetricsReport` giữ giá trị `null` — chỉ đo từ M3/M4).

### 3.4. Recursive Secret Scrubbing & JSON Logging (`src/traffic_vn/logging_utils.py`)
Kế thừa trực tiếp bài học hardening của Project 1 (`edge-mtmc-tracker/common/logging.py`):
- Xuất 1 dòng JSON ra `stdout`: `{ts_iso, level, service, cam_id, frame_id, error_code, msg, latency_ms, suppressed_count, context}`.
- Rate-limiting `10.0s` theo khóa `(cam_id, error_code)` dùng `clock_fn: Callable[[], float]` tiêm được.
- **Đệ quy `scrub_secrets(value)`** xử lý mọi kiểu `Mapping` (kể cả `MappingProxyType`), `list`, `tuple`, `set`, `frozenset`, `bytes`, `BaseException`, và hàm `json.dumps(..., default=lambda o: scrub_secrets(str(o)))`:
  - Che URI userinfo tham lam chứa cả ký tự `@` trong mật khẩu: `([a-z][a-z0-9+.-]*://)([^\s/?#"']+)@` -> `\1***:***@`.
  - Che `Bearer ...` và `Basic ...` (`Authorization: (Bearer|Basic) [^\s"']+`).
  - Che `KGAT_[A-Za-z0-9_-]+`, `KAGGLE_API_TOKEN=...`, `KAGGLE_KEY=...`, và mọi khóa nhạy cảm (`password|passwd|secret|token|api[-_]?key|authorization|dsn|kaggle_key`) bất kể nháy đơn/nháy kép hay khoảng trắng.

---

## 4. Pipeline Nạp Dữ Liệu & Kiểm Chứng QA (`src/traffic_vn/data_centric/`)

### 4.1. `drive_ingest.py` — Tải chọn lọc Google Drive & Cắt Clip An Toàn `.MOV`/`.mp4`
- **Khám phá `gdrive` binary:** Dùng `shutil.which("gdrive")` kèm biến cấu hình/env `GDRIVE_BIN` (vì plugin CLI có thể nằm ở PATH động); nếu thiếu -> log & raise `AppError(CV_INGEST_001)`.
- **File M1 mặc định (`configs/datasets/m1_sources.yaml`):**
  - `HD_1.920 x 1.080_IMG_0578.MOV` (`1TW7ZnmMuHx2syMIKGz9DUy_tfuKW4Gn9`, `1.1 GB`) -> **`val` (`session_id = "vid1908_img0578"`)**.
  - `4K_3.840 x 2.160_IMG_0577.MOV` (`1OIb0qAHkmfACCBMKjmvkV_FYS0Tg_rhl`, `2.0 GB`) -> **`test` (`session_id = "vid1908_img0577"`)**.
  - **Không** cắt 1 video ngắn thành cả `train` và `val` trong M1 (tách cứng ở cấp `source_file_id`). Cho M2 trở đi nếu cắt nhiều clip trong cùng 1 file `4–5 GB`, bắt buộc chừa khoảng đệm `min_gap_sec = 600.0` (`10 phút`, khớp `03-DATASETS-AND-BENCHMARKS.md`) tính theo khoảng `[start, start + dur]`.
- **Xử lý `.MOV` Apple (VFR, rotation, metadata tracks `tmcd`/`meta`):**
  - Chạy `ffprobe -v error -show_entries stream=... -of json` trước khi cắt để kiểm tra `avg_frame_rate` vs `r_frame_rate` (VFR) và `side_data_list` / tag `rotate`.
  - Khi cắt clip bằng `ffmpeg`: luôn truyền `-map 0:v:0 -an` (bỏ track metadata QuickTime/âm thanh tránh lỗi mux).
  - Kiểm tra `keyframe PTS` quanh `start_sec`; nếu sai lệch keyframe `> 2.0s` hoặc nguồn là VFR / có rotation flag -> tự động chuẩn hóa `-c:v libx264 -preset fast -crf 18 -fps_mode cfr` (đảm bảo constant-FPS cho lấy mẫu `10 FPS` chính xác và tự động áp rotation chuẩn OpenCV).
  - Ghi lại thông số thực đo từ `ffprobe` trên file clip đích (`actual_start_sec`, `duration_sec`, `fps`, `width`, `height`, `sha256`) vào `data/prepared/vn_clips/manifest.json`.

### 4.2. `kaggle_ingest.py` — Tải an toàn 2 Bộ Kaggle Đã Khóa
- **Allowlist cứng:** `ALLOWED_KAGGLE_SLUGS = frozenset({"duydieunguyen/licenseplates", "wirqhuy/vietnamese-license-plate-ocr"})`. Mọi slug khác đều bị từ chối với `CV_DATA_001`.
- **Xác thực đúng giao thức REST API v1 của Kaggle:**
  - Nếu đọc từ `~/.kaggle/access_token` hoặc `KAGGLE_API_TOKEN` (`KGAT_*`): gửi `Authorization: Bearer <token>`.
  - Nếu fallback đọc từ `~/.kaggle/kaggle.json` (`{"username": "...", "key": "..."}`): gửi **HTTP `Basic`** (`base64(f"{username}:{key}")`), *không* gửi `Bearer`.
  - Hỗ trợ giải nén an toàn chống *Zip-Slip* (`member_path.resolve().is_relative_to(dest_dir.resolve())`) và kiểm tra HTTP 401/403 -> `CV_INGEST_001` (đã scrub token).

### 4.3. `lpd_prepare.py` — Chuẩn hóa 4-Corner LPD (`duydieunguyen/licenseplates`)
1. Dò cấu trúc thư mục thực tế (chuẩn hóa cả `valid/` lẫn `val/`, hỗ trợ `dataset.yaml` / `data.yaml`, ánh xạ `{0: "LpD", 1: "LpV"}`). Nếu nguồn chỉ có `train/` hoặc split chưa đủ `val`, tách theo `70/30` deterministic (seed cố định) **sau khi gom cụm `pHash`**, giữ nguyên split gốc nếu nguồn đã chia `train` & `val/valid` và không có rò rỉ.
2. **Tiền xử lý đa giác (`polygon_utils.py`):**
   - Clip toàn bộ tọa độ gốc về `[0.0, 1.0]` **trước** khi tính diện tích và bbox (để keypoint luôn nằm trong bbox, không bị YOLO-Pose loại bỏ). Loại bỏ nếu có `NaN/Inf`, nằm ngoài `[-0.05, 1.05]` trước khi clip, hoặc `< 4` đỉnh, hoặc diện tích sau clip `< 1e-4`.
   - **Nếu có `> 4` đỉnh:** ưu tiên chạy `cv2.convexHull` -> tìm kiếm nhị phân tham số `epsilon` cho `cv2.approxPolyDP` để thu gọn về đúng **4 đỉnh lồi** (bảo toàn hình thang phối cảnh nghiêng!) và kiểm chứng `IoU(orig_poly, quad_4) >= 0.85`; chỉ fallback sang `cv2.minAreaRect` nếu `approxPolyDP` không tạo được tứ giác đạt `IoU >= 0.85`.
3. **Sắp xếp 4 đỉnh theo thứ tự bất biến `[TL, TR, BR, BL]` (giải quyết dứt điểm lỗi xoay 90° ở góc `±40°..±55°`):**
   - Đầu tiên ép **chiều kim đồng hồ (CW)** trong hệ tọa độ ảnh (`+x` phải, `+y` xuống): kiểm tra 4 tích có hướng cạnh liên tiếp $c_i = (p_{(i+1)\%4} - p_i) \times (p_{(i+2)\%4} - p_{(i+1)\%4})$:
     - Nếu cả 4 cùng âm (CCW) -> đảo ngược thứ tự để thành cả 4 cùng dương (CW).
     - Nếu lẫn dấu (đa giác lõm hoặc tự cắt) -> loại bỏ mẫu và ghi lý do `non_convex_polygon` vào `audit_report.json`.
   - Trên vòng CW `4` đỉnh dưới giả thiết miền góc nghiêng thực tế của camera giao thông `|roll| < 45°`, chọn cạnh đỉnh (**top edge**) là cạnh trong 4 cạnh nối `(p_i, p_{(i+1)%4})` thỏa đồng thời hướng gần ngang (`|dx| >= |dy|`, hoặc góc cạnh so với phương ngang nhỏ) và có trung bình tọa độ $y$ nhỏ nhất `min((y_i + y_{i+1}) / 2)`:
     - Khi quay biển `LpV` tỷ lệ `4:3` ở `±35°..±44°`, vector cạnh trên vẫn là cạnh có thành phần ngang hướng sang phải (`dx > 0`) và nằm ở phía trên (khác hoàn toàn cách chia `x` thô sơ vốn đảo `TL` và `BL` ở góc `40°`!).
     - Gán điểm đầu cạnh trên là `TL` (`dx > 0`), điểm kế theo chiều CW là `TR`, tiếp theo là `BR`, và cuối cùng là `BL`.
4. Xuất `bbox_xywh_norm` bao khít 4 điểm đã clip `[0.0, 1.0]` và nhãn YOLO-Pose (`cls cx cy w h x_tl y_tl 2 x_tr y_tr 2 x_br y_br 2 x_bl y_bl 2`) cùng `data/prepared/lpd/dataset.yaml` & `audit_report.json`.

### 4.4. `lpr_prepare.py` — QA & Chuẩn hóa OCR (`wirqhuy/vietnamese-license-plate-ocr`)
1. Parse ảnh + nhãn gốc (`lp_ocr_dataset_vi/...`), kiểm tra đọc được bằng OpenCV/Pillow.
2. Chuẩn hóa chuỗi (`plate_text_raw`, `plate_text_norm`), thống kê bảng chữ cái, độ dài chuỗi, `aspect_ratio`, ước lượng `1 dòng` vs `2 dòng`, tỷ lệ khớp VN Regex (`24/2023` & `79/2024`).
3. Tính đa chữ ký chống trùng lặp chặt (`sha256` exact match, `pHash(hash_size=16)`, `dHash(hash_size=16)`), phát hiện:
   - Ảnh trùng chính xác (`sha256`) hoặc gần trùng (`pHash16 <= 4 AND dHash16 <= 4`) giữa các split -> gom cụm trước khi tách split hoặc loại bản trùng khỏi `val/test` + ghi log đầy đủ danh sách ID đã lọc & mọi ca **cùng ảnh nhưng khác nhãn** (`label_conflict`) vào `audit_report.json` (tuyệt đối không xóa nhầm hai biển số khác nhau chỉ khác 1 ký tự như `59A-12345` vs `59A-12346`!).

### 4.5. `qa_gate.py` — Pure Read-Only Verifier (`CV_DATA_001`)
Khác biệt rạch ròi với bước chuẩn bị (`prepare`): `qa_gate.py` **chỉ đọc và kiểm chứng**, tuyệt đối không tự ý xóa dữ liệu; raise `AppError(CV_DATA_001)` fail-fast nếu vi phạm bất kỳ điều kiện nào:
1. Bất kỳ split bắt buộc nào (`train`, `val`) rỗng (`count == 0`).
2. `LPD`: trùng `pHash(8x8) <= 2` hoặc `sha256` giữa `train` và `val/test`.
3. `LPR`: trùng `sha256` hoặc `(pHash16 <= 4 and dHash16 <= 4)` giữa `train` và `val/test`.
4. `VN Clips`: trùng `session_id` giữa `train`/`val`/`test`, hoặc cùng `source_file_id` có hai khoảng thời gian `[start_a, end_a]` và `[start_b, end_b]` giao nhau hoặc cách nhau `< min_gap_sec` (`max(start_a, start_b) - min(end_a, end_b) < min_gap_sec`, mặc định `600.0s`).

---

## 5. Detector Abstraction, All-Nano Budget Guard & Baseline `B0`

### 5.1. `BaseDetector` & `ModelBudgetGuard` (`src/traffic_vn/detectors/`)
- `base.py`: `Protocol BaseDetector` thống nhất interface với Project 1 (`cv-edge-sdk` ready) + **Layer 5 Runtime Boundary Guard**:
  - Thuộc tính: `model_name: str`, `param_count: int`, `backend: str`
  - Phương thức: `warmup(iters: int = 2) -> None`, `predict(frame_bgr: np.ndarray) -> list[Detection]`, `predict_batch(frames_bgr: Sequence[np.ndarray]) -> list[list[Detection]]`
  - `validate_detections(detections: Sequence[Detection], frame_w: int, frame_h: int) -> list[Detection]`: kiểm chứng biên runtime cho mọi backend — lọc/clip các box nằm trong `[0..W, 0..H]`, đảm bảo `x1 < x2`, `y1 < y2`, `finite`, `0 <= conf <= 1`, `class_id in 0..5`; phát cảnh báo rate-limited `CV_TRACK_001` nếu backend trả tọa độ hỏng trước khi đưa vào tracker.
- `budget.py`: `check_nano_budget(param_count: int, onnx_path: Path | None = None, hard_cap: int = 3_000_000, max_onnx_mb: float = 12.5)`:
  - Nếu `param_count > hard_cap` (`3_000_000`) -> raise `AppError(CV_MODEL_005)` (đồng bộ tuyệt đối với `01`, `04`, `ADR-001` và smoke test!).
  - Nếu `onnx_path is not None`: kiểm tra tồn tại file (`CV_MODEL_001`), nếu `file_bytes / (1024 * 1024) > max_onnx_mb` (`12.5 MiB` cho FP32) -> raise `AppError(CV_MODEL_005)`.
- `yolo_adapter.py` *(cô lập `AGPL-3.0`)* & `onnx_adapter.py` *(`onnxruntime` sạch)*:
  - **Đồng bộ tham số inference tuyệt đối để bảo đảm Parity:** cả `YOLO11nDetector` và `OnnxNanoDetector` đều dùng `imgsz=640`, **`rect=False` (letterbox vuông `640x640`)**, **`conf_floor=0.10`** *(không lọc `0.25` làm đói stage 2 của ByteTrack!)*, **`iou_thres=0.70`**, `agnostic_nms=True`, `max_det=500`.
  - **`OnnxNanoDetector` post-processing:** nhận tensor `(B, 84, 8400)` (export `nms=False, dynamic=False, imgsz=640, opset=17`), transpose `(B, 8400, 84)`, lọc trước chỉ lấy 6 cột COCO tương ứng `COCO_TO_CANONICAL`, lọc `max_conf >= conf_floor`, chuyển `cx,cy,w,h -> x1,y1,x2,y2`, chạy `cv2.dnn.NMSBoxes(..., score_threshold=conf_floor, nms_threshold=iou_thres)` (agnostic), rồi **un-letterbox** `(x - pad_w) / scale`, `(y - pad_h) / scale` và clip về `(0..W, 0..H)`.
- **`eval/check_detector_parity.py`:** So sánh `YOLO11nDetector` (FP32) vs `OnnxNanoDetector` (`CPUExecutionProvider` & `CUDAExecutionProvider`) trên 50 khung hình mẫu từ `IMG_0578.MOV`, yêu cầu đầy đủ **4 cổng** (không thể lách):
  - `matched_recall >= 0.98`
  - `matched_precision >= 0.98`
  - `class_agreement == 1.0`
  - `mean_matched_iou >= 0.98`

### 5.2. `BaselineByteTrack` (`src/traffic_vn/tracking/baseline_bytetrack.py`)
- Matching **per-class** độc lập trên từng `class_id in {0..5}` (khớp hoàn toàn `VanillaByteTrackAdapter` của Project 1).
- Siêu tham số tường minh: `high_conf=0.55`, `conf_low=0.15`, `activation_thres=0.55`, `iou_thres=0.20`, `min_consecutive_frames=3`, `lost_track_buffer_sec=2.0` -> **`lost_track_buffer_frames = max(1, round(2.0 * effective_fps))`** (để so sánh công bằng giữa `30 FPS`, `15 FPS` và `10 FPS`!).
- Hàm `update(detections, frame_idx, ts_ms)` và `predict_only(frame_idx, ts_ms)`: trong `predict_only()`, luôn **clamp** trạng thái Kalman `(a >= 0.05, h >= 1.0)` trước khi dựng `xyxy` và clamp trong khung hình để không bao giờ sinh box suy biến `x2 <= x1` hay `y2 <= y1`.

---

## 6. M1 Benchmark & Proxy Evaluation Harness (`eval/`)

### 6.1. `eval/proxy_metrics.py` — Baseline Giao thông VN trên `IMG_0578.MOV` & `IMG_0577.MOV`
Chạy `YOLO11n` Zero-Shot (GPU + ONNX CPU) + `BaselineByteTrack` ở hai chế độ:
- Native FPS (`~30 FPS`)
- Simulated low-FPS (`10 FPS` bằng cách lấy mẫu `frame_idx % step == 0` với `effective_fps = 10.0`)

Các chỉ số xuất ra `eval/results/M1_vn_proxy_baseline.json` (có bước `warmup(iters=5)` trước khi bắt đầu tính latency):
1. `track_fragmentation_rate_per_1k_frames`: số track **đã xác nhận (`confirmed`)** sinh mới bên trong vùng nội ROI (cách biên `>= 5%`) **sau cửa sổ khởi động clip (`frame_idx >= warmup_frames`, mặc định `15` frames)** trên `1.000` frame — loại bỏ nhiễu khởi tạo ở frame 0!
2. `short_track_ghost_ratio`: tỷ lệ track sinh ra có tuổi đời **`age_frames < 5`** (tách riêng với `stationary_short_ghost_ratio` [`age < 10 and displacement < 10 px`] để **không** phạt nhầm xe đứng chờ đèn đỏ lâu dài `age >= 15`!).
3. `low_conf_detection_ratio`: tỷ lệ detection trong `[0.25, 0.55)` trên tổng số detection `>= 0.25`.
4. `class_distribution`: đếm theo 6 lớp chuẩn (`motorbike`, `car`, `bus`, `truck`, `bicycle`, `person`).
5. `runtime_perf`: `fps`, `det_latency_p50_ms`, `det_latency_p95_ms`, `track_latency_p95_ms`, **`peak_vram_mb` đo qua `pynvml` (`nvidia-ml-py`) process/device memory** (bắt chính xác cả PyTorch lẫn `onnxruntime-gpu`!), `peak_rss_mb`, `param_count`, `onnx_size_mb`.

### 6.2. `eval/bench_visdrone_b0.py` — Anchor Tracking Baseline trên `VisDrone2019-MOT-val`
- Mặc định đọc từ `../edge-mtmc-tracker/data/prepared/visdrone_mot/val` (kiểm tra sự tồn tại của `seqinfo.ini` và `gt/gt.txt` chứa `{1, 8, 13}`).
- Chấm theo hai chế độ tách bạch rõ ràng:
  1. **`native_30fps`**: Chạy đầy đủ mọi frame `1..N`, chấm chuẩn `VisDroneMot2DBox` class-agnostic (`TrackEval` + `eval/trackeval_shim.py`).
  2. **`simulated_10fps` (`frame_step=3`)**: Lấy mẫu frame `1, 4, 7, ...`, **đồng thời lọc và đánh lại số thứ tự frame `1..M` cho `gt.txt` + cập nhật `seqLength = M`** trong bộ nhớ trước khi đưa vào `TrackEval`, đảm bảo không bao giờ phạt oan 2/3 ground truth làm False Negatives!
- Xuất `eval/results/M1_visdrone_b0.json` (`HOTA`, `IDF1`, `MOTA`, `IDSW`).

---

## 7. Kế hoạch Kiểm thử, Feedback Loop & Chuẩn 7 Lớp (`M1 Exit Gate`)

### 7.1. Ma trận Ánh xạ 7-Layer Deterministic Guardrails
| Layer | Cơ chế thực thi trong `M1` | Tệp cấu hình / Module |
|---|---|---|
| **L1 — Codebase Shape** | Refinement types (`CanonicalClassId`, `NormalizedCoord`, `ConfScore`), `extra="forbid"`, `ErrorCode(StrEnum)`, `Protocol BaseDetector` | `schemas.py`, `errors.py`, `detectors/base.py` |
| **L2 — Static Analysis** | `ruff format`, `ruff` (`E/F/I/UP/B/SIM`), **`TID251` import-boundary** (cấm `ultralytics` ngoài `yolo_adapter.py` & `cv2.imshow`), **`mypy --strict`** | `pyproject.toml` |
| **L3 — Testing** | Contract tests dùng **fixture thật** (clip `.mp4` sinh thật + `.zip` Zip-Slip thật), **Property-based testing (`hypothesis`)**, 4-gate ONNX parity & live smoke test | `tests/unit/`, `tests/integration/` |
| **L4 — Formal Methods** | Chủ động không áp dụng ở `M1` *(chỉ xem xét cho FSM vi phạm ở `M4`)* | — |
| **L5 — Runtime Checks** | `validate_detections()` tại biên `BaseDetector`, `check_nano_budget()` (`CV_MODEL_005`), `qa_gate` (`CV_DATA_001`), `ALLOWED_KAGGLE_SLUGS`, `scrub_secrets()` đệ quy, clamp `predict_only()` | `detectors/`, `data_centric/qa_gate.py`, `logging_utils.py` |
| **L6 — Feedback Loop** | **1 lệnh `./ops/verify.sh` (`< 30s`)** chạy Format + Lint + `TID251` + `mypy --strict` + Fast Tests, phản chiếu 1-1 trên **`.github/workflows/ci.yml`** | `ops/verify.sh`, `.github/workflows/ci.yml` |
| **L7 — Agent Judgment** | File **`AGENTS.md` siêu mỏng (`<= 30` dòng)**: chỉ trỏ `./ops/verify.sh` & quy tắc không cơ học hóa được *(tuyệt đối không lặp rule L1–L6)* | `AGENTS.md` |

### 7.2. Unit, Contract & Property-Based Tests (`tests/unit/` — chạy `< 15s`, zero network/GPU)
1. `test_logging_utils.py`: kiểm chứng JSON 1 dòng, rate-limit `10s` với mock clock, và tất cả ca hồi quy Project 1 của `scrub_secrets`: `KGAT_*`, `rtsp://user:p@ss@host`, `Authorization: Bearer/Basic`, `KAGGLE_KEY`, `BaseException`, `set`, `bytes`, `MappingProxyType`, `json.dumps` fallback.
2. `test_taxonomy_and_schemas.py`: ánh xạ COCO -> 6 lớp chuẩn, reject extra fields, từ chối `NaN`/`Inf`/`x2 <= x1`/`class_id=9`, `validate_detections()` phát `CV_TRACK_001`, và `check_nano_budget` chặn `> 3_000_000` params hoặc `ONNX > 12.5 MiB` (`CV_MODEL_005`).
3. `test_lpd_prepare.py`: kiểm chứng **xoay `LpV` `±40°`, `±45°`, `±55°`**, đảo ngược CCW -> CW, loại đa giác tự cắt/lõm, rút gọn `> 4` đỉnh bằng `convexHull + approxPolyDP` giữ nguyên hình thang (IoU >= 0.85), clip tọa độ `[-0.05, 1.05] -> [0.0, 1.0]` trước khi tạo bbox, và chuẩn hóa cả `valid/` lẫn `val/`.
4. `test_lpr_prepare_and_qa_gate.py`: parse OCR, thống kê 1 dòng/2 dòng & VN Regex, phân biệt biển gần giống nhau (`59A-12345` vs `59A-12346` KHÔNG bị xóa nhầm), phát hiện `label_conflict`, và `qa_gate.py` (pure verifier) raise `CV_DATA_001` khi trùng `sha256`/`pHash`, split rỗng, hoặc interval overlap / `gap < min_gap_sec`.
5. `test_kaggle_and_drive_ingest.py` *(ưu tiên Real Fixtures)*: tạo **file `.zip` thật** chứa đường dẫn Zip-Slip (`../../evil.txt`) để test extractor, tạo **clip `.mp4` thật** bằng OpenCV/FFmpeg chạy qua `ffprobe` & `ClipSlicer` (test `-map 0:v:0 -an` & actual `ffprobe` metadata), kèm test allowlist slug (`CV_DATA_001`), `Bearer` vs `Basic`, và `gdrive` missing (`CV_INGEST_001`).
6. `test_detectors_and_parity.py`: unit test `OnnxNanoDetector` (dùng dummy tensor `(1, 84, 8400)`), letterbox / un-letterbox, NMS `iou=0.70`, `conf_floor=0.10`, empty detections, và 4-gate parity.
7. `test_baseline_tracker_and_visdrone.py`: `BaselineByteTrack` per-class matching, `lost_track_buffer` scale theo `effective_fps`, clamp `(a, h)` trong `predict_only()`, `ProxyMetricsReport` (loại warmup 15 frames, không phạt xe đứng yên lâu), và subsample `VisDrone gt.txt` ở `10 FPS`.
8. `test_properties.py` *(Layer 3 Property-Based Testing qua `hypothesis`)*:
   - Ngẫu nhiên hóa tứ giác lồi + góc xoay `[-44°, +44°]` + hoán vị / đảo CCW đỉnh -> `order_4corners_cw` luôn cho tích có hướng CW dương và giữ đúng tập đỉnh.
   - Ngẫu nhiên hóa danh sách `ClipManifestItem` đa `split` -> `qa_gate` không bao giờ bỏ sót cặp giao nhau hoặc cách `< min_gap_sec`.
   - Ngẫu nhiên hóa cấu trúc lồng nhau chứa token `KGAT_*` / URI password có `@` / `Basic` -> `scrub_secrets` bảo đảm chuỗi bí mật **không bao giờ** xuất hiện trong JSON output.

### 7.3. Live Integration Smoke Test (`tests/integration/test_m1_smoke.py`)
- `@pytest.mark.integration`: đọc 1 clip thật trong `data/prepared/vn_clips/`, chạy `OnnxNanoDetector` (`yolo11n.onnx`) + `BaselineByteTrack` + `compute_proxy_metrics`, khẳng định không crash, `param_count <= 3_000_000`, `onnx_size_mb <= 12.5`, schema JSON hợp lệ.

### 7.4. Lệnh Xác minh Cứng — Layer 6 (`./ops/verify.sh` & CI) + Layer 7 (`AGENTS.md`) + Benchmark Gate
1. **Fast Feedback Loop (< 30s, chạy tại local & trên `.github/workflows/ci.yml` mọi push/PR):**
   ```bash
   ./ops/verify.sh
   # Bên trong chạy tuần tự với set -euo pipefail:
   #   1) ruff format --check .
   #   2) ruff check .                  # gồm cả TID251 AGPL & cv2.imshow boundary
   #   3) mypy src/traffic_vn           # strict = true
   #   4) pytest tests/unit -q          # gồm hypothesis properties & real-fixture contracts
   ```
2. **Layer 7 (`AGENTS.md` tối giản `<= 30` dòng):** Chỉ ghi lệnh `./ops/verify.sh`, bố cục thư mục và nguyên tắc không thể cơ học hóa (không bịa số `STATUS.md`, không trộn dataset Kaggle ngoài allowlist); **cấm** lặp lại rule đã được `ruff`/`mypy`/`pytest` kiểm tra.
3. **Data QA & M1 Benchmark Exit Gate (chạy trên máy đích RTX 5060 sau khi tải data):**
   ```bash
   .venv/bin/python -m traffic_vn.data_centric.qa_gate --all
   .venv/bin/python eval/check_detector_parity.py
   .venv/bin/python eval/proxy_metrics.py --out-json eval/results/M1_vn_proxy_baseline.json
   .venv/bin/python eval/bench_visdrone_b0.py --out-json eval/results/M1_visdrone_b0.json
   .venv/bin/pytest tests/integration/test_m1_smoke.py -v
   ```
   Sau đó cập nhật kết quả thật từ `M1_vn_proxy_baseline.json`, `M1_visdrone_b0.json`, `lpd/audit_report.json` và `lpr/audit_report.json` vào [STATUS.md](../../../STATUS.md).

---

## 8. Bàn giao Hợp đồng sang `M2` (Data-Centric Active Learning & Perspective Tracker)

Sau khi `M1` đóng gói xong, `M2` dùng trực tiếp các đầu ra từ `M1`:
- `data/prepared/vn_clips/manifest.json`: giữ nguyên tập `val`/`test` (`IMG_0578.MOV` / `IMG_0577.MOV`), bổ sung `VID_2107` & `VID_1908` `train` clips để chạy Teacher ngoại tuyến + `Hard-Case Miner`.
- `BaseDetector` (`predict`, `predict_batch`, `warmup`) & `OnnxNanoDetector`: gắn trọng số fine-tuned `E1` vào cùng interface để so sánh trước/sau trực tiếp bằng `eval/proxy_metrics.py`.
- `BaselineByteTrack`: làm chuẩn đối chứng trực tiếp với **Perspective-Aware `C-BIoU + NSA Kalman`** ở `10–15 FPS`.
