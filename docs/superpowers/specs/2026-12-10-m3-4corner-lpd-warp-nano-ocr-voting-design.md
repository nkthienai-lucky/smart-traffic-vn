# M3 Design Spec — 4-Corner Nano LPD, Perspective Rectification + 2-Line Split, Nano LPR OCR & Quality-Weighted Temporal Voting (`smart-traffic-vn`)

- **Ngày lập:** `2026-12-10` *(Đã cập nhật đầy đủ theo Adversarial Spec Audit: `C1–C2`, `M3–M7`, `m1–m3`)*
- **Trạng thái:** `Spec Ready (7-Layer Guardrails & Audited)`
- **Phạm vi Milestone:** `M3` — Hoàn thiện toàn bộ phân hệ nhận diện & đọc biển số xe Việt Nam **All-Nano Edge (`src/traffic_vn/lpr/`)**: **4-Corner Nano LPD** (`YOLO11n-pose` 2 lớp `LpD`/`LpV` + 4 góc `[TL, TR, BR, BL]` đối chiếu Box-Only Baseline), **Perspective Rectification & 2-Line Energy-Valley Split** (`CV_LPR_001`), **Pure-PyTorch Nano CRNN OCR** (`0.85M` params, `Apache-2.0`/`MIT`-clean ONNX runtime không phụ thuộc `torch`), **Lazy Best-Zone LPR Trigger** (anti-spam + early-exit), **Quality-Weighted Temporal Voting + Position-Aware VN Grammar** (`CV_LPR_002`), kiểm chứng 4-gate ONNX parity + benchmark ablation tĩnh, stress-test nghiêng phối cảnh và replay end-to-end trên `VID_2107`/`VID_1908`.

---

## 1. Bối cảnh & Ngân sách Mô hình All-Nano (`M3`)

### 1.1. Tài sản đã có sau `M1` & `M2`
1. **Dữ liệu đã QA (`qa_gate --all --require-m2 PASS`):**
   - **`LPD` (`duydieunguyen/licenseplates`):** `data/prepared/lpd/` gồm **`3,384` train / `1,118` val** (`LpV = 3,534`, `LpD = 1,586`), đã chuẩn hóa toàn bộ sang format **YOLO-Pose 4 keypoints** (`kpt_shape: [4, 3]`, `flip_idx: [1, 0, 3, 2]`, thứ tự kim đồng hồ `[TL, TR, BR, BL]`), `0` rò rỉ pHash/SHA-256.
   - **`LPR` (`wirqhuy/vietnamese-license-plate-ocr`):** `data/prepared/lpr/` gồm **`5,256` train / `1,292` val**, tập ký tự chuẩn **`VN_OCR_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZĐ"` (`37` ký tự)** *(trong dữ liệu gốc thực tế xuất hiện `36` ký tự — chữ cái `W` có `0` mẫu, vẫn giữ trong schema chuẩn hóa; tỷ lệ hợp lệ VN Regex ban đầu `98.24%`, `2-line: 4,951`, `1-line: 1,597`, `0` trùng lặp)*.
   - **Vehicle Detector + Tracker (`c180465`):** `YOLO11n_vn_e1` (`mAP50 = 0.4938`, `motorbike = 0.6719`) + `PerspectiveCBIoUTracker` đã chạy ổn định trên 4 clip val/test `VID_2107`/`VID_1908`.

### 1.2. Ngân sách Tham số & Kích thước (`All-Nano Budget`)
Tuân thủ tuyệt đối `docs/04-ALGORITHMS-AND-NANO-MODELS.md` và `check_nano_budget`:

| Stage | Kiến trúc (`Offline Train` -> `Online ONNX`) | Tham số thật (`Hard Cap <= 3M`) | ONNX `FP32` Cap | Input / Output Tensor Contract |
|---|---|---|---|---|
| **LPD 4-Corner** | `YOLO11n-pose` (`nc=2`, `kpt_shape=[4,3]`) | **`2,662,458`** (`<= 3,000,000`) | **`<= 12.5 MiB`** | Input `(1, 3, 416, 416)` · Output `(1, 18, 3549)` (`4 box + 2 cls + 12 kpt`) |
| **LPD Box Baseline** | `YOLO11n` (`nc=2`, box-only ablation) | **`2,590,230`** (`<= 3,000,000`) | **`<= 12.5 MiB`** | Input `(1, 3, 416, 416)` · Output `(1, 6, 3549)` (`4 box + 2 cls`) |
| **LPR OCR Nano** | `NanoPlateCRNN` (`PyTorch` -> `ONNX`, license sạch) | **`851,942`** (`< 2,000,000`) | **`<= 12.5 MiB`** | Input `(1, 3, 40, 160)` **RGB** (`[-1, 1]` norm) · Output `(1, 40, 38)` CTC logits (`0=blank + 37 chars`) |

### 1.3. Non-Goals trong `M3`
- Chưa hiệu chuẩn ma trận **Homography mặt đường**, đo vận tốc km/h hay FSM vi phạm (thuộc **`M4`**).
- Chưa build **TensorRT FP16/INT8**, **OpenVINO IR**, **MediaMTX**, FastAPI UI hay `Rerun .rrd` (thuộc **`M5`**).
- Chưa tích hợp nhánh `LprDisagreementCount` quay lại re-train detector (thuộc **`M6`**).

---

## 2. Thiết kế Thuật toán & Mô-đun `src/traffic_vn/lpr/`

Mọi module runtime trong `src/traffic_vn/lpr/` **phải sạch hoàn toàn `AGPL-3.0` (`ultralytics`)** và **không bắt buộc `torch`** trong môi trường CPU Edge (`--extra cpu`).

### 2.1. `src/traffic_vn/lpr/grammar.py` — Ngữ pháp Biển số VN & Position-Aware Correction
- Định nghĩa nguồn chuẩn dùng chung (và `lpr_prepare.py` re-export `normalize_plate_text` / `is_valid_vn_plate` để giữ tương thích toàn bộ test M1+):
  - `VN_OCR_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZĐ"` (`37` ký tự; CTC `blank = 0`, tổng logits = `38`).
  - `normalize_plate_text(raw: str) -> str`: viết hoa, chuyển `Ð` (`U+00D0`) sang `Đ` (`U+0110`), loại ký tự phân cách (`-`, `.`, dấu cách), giữ `[A-Z0-9Đ]`.
  - `VN_PLATE_PATTERNS` & `is_valid_vn_plate(norm_text: str) -> bool`: bao gồm ô tô (`^[0-9]{2}[A-Z][0-9]{4,5}$`), xe máy 1/2 chữ cái (`^[0-9]{2}[A-Z][A-Z0-9][0-9]{4,5}$`), xe máy điện / biển đặc thù `MĐ` & `TĐ` (`^[0-9]{2}(?:MĐ|TĐ)[0-9]?[0-9]{4,5}$`), biển đặc biệt (`LD/KT/NG/NN/QT/CV/DA/MK/MD/TD/HC`), và biển quân sự (`2 chữ cái + 4..5 số`).
- **`correct_plate_with_grammar(raw_text: str, char_probs: np.ndarray | None = None) -> tuple[str, bool]`:**
  1. Nếu `norm` đã hợp lệ `is_valid_vn_plate(norm)` -> trả `(norm, True)` nguyên vẹn (**bất biến / idempotent**).
  2. Nếu chưa hợp lệ và `len(norm) in 6..10`, rà qua các mẫu template độ dài bằng `len(norm)` với quy tắc nhầm lẫn theo vị trí:
     - **Vị trí chữ số:** `O/D/Q -> 0`, `I/L -> 1`, `Z -> 2`, `A -> 4`, `S -> 5`, `G -> 6`, `T -> 7`, `B -> 8`.
     - **Vị trí chữ cái:** `0 -> D/O`, `8 -> B`, `5 -> S`, `4 -> A`, `2 -> Z`, `1 -> I`, `6 -> G`, `7 -> T`, plus `D -> Đ` / `0 -> Đ` khi hợp template `MĐ`/`TĐ` hoặc `TĐ`/`MD` ở vị trí thứ 2–3.
     - Khi truyền `char_probs` (shape `(L, 37)`), chấm điểm ứng viên bằng tổng `char_probs[pos, alt_idx]` để chọn cách sửa ít sai nhất; nếu không truyền `char_probs`, chọn phương án đổi ít ký tự nhất.
  3. **An toàn tuyệt đối:** Không thay đổi độ dài, không bịa ký tự ngoài `VN_OCR_ALPHABET`; chỉ trả `(_, True)` nếu kết quả khớp `is_valid_vn_plate`.

### 2.2. `src/traffic_vn/lpr/rectify.py` — Validation 4 Góc, Perspective Warp & 2-Line Split
- Định nghĩa kiểu **`PixelCorners4`** (`tuple[tuple[float, float], ...]` trong tọa độ pixel — phân biệt rạch ròi với `Corners4` chuẩn hóa `[0, 1]` ở `schemas.py`):
1. **`validate_and_order_corners(corners_px, image_wh, min_area_px=64.0) -> PixelCorners4`:**
   - Kiểm tra tọa độ hữu hạn, kẹp về `[0, W]` × `[0, H]`. Bọc `order_4corners_cw` trong `try ... except PolygonValidationError`: nếu đa giác tự cắt/không lồi, diện tích `< min_area_px`, hoặc bất kỳ cạnh nào `< 4.0 px` -> raise `AppError(ErrorCode.CV_LPR_001, ...)`.
2. **`find_2line_split_row(plate_bgr, low_frac=0.42, high_frac=0.58) -> int`:**
   - Tính năng lượng hàng từ biên dọc/ngang nhỏ (Sobel) + độ tối mực tương đối trong dải `[low_frac*H, high_frac*H]`, cộng prior bậc hai nhẹ về `0.50*H`, đảm bảo cả nửa trên và nửa dưới có chiều cao tối thiểu **`>= 8 px`**.
3. **`split_and_concat_2line(plate_bgr, canonical_2line_wh=(96, 72), out_wh=(160, 40)) -> np.ndarray`:**
   - Chuẩn hóa ảnh 2 dòng về kích thước tối thiểu `(96, 72)` *(tránh rách/thiếu pixel trên ảnh crop nhỏ)*, tìm `split_row` qua `find_2line_split_row`, resize mỗi nửa về `(out_w // 2, out_h)` rồi ghép ngang `[top | bottom]` -> `(40, 160, 3) uint8` (BGR).
4. **`warp_plate_4corner(image_bgr, corners_px, plate_class, out_wh=(160, 40)) -> np.ndarray`:**
   - Gọi `validate_and_order_corners` (`CV_LPR_001` nếu suy biến).
   - `LpD` (1 dòng): `cv2.getPerspectiveTransform` + `cv2.warpPerspective` trực tiếp về `(160, 40)`.
   - `LpV` (2 dòng): nắn phẳng về `(96, 72)` -> `split_and_concat_2line(..., out_wh=(160, 40))`.
5. **`preprocess_lpr_crop(image_bgr, estimated_lines, out_wh=(160, 40), mode="split_2line") -> np.ndarray`:**
   - Pipeline thống nhất cho dataset `LPR` (`mode="split_2line"` vs ablation `mode="raw_resize"`).
6. **`compute_laplacian_sharpness(crop_bgr) -> float` & `compute_plate_quality(plate_bgr, lpd_conf, corners_px) -> float`:**
   - Trả `0.0` an toàn nếu ảnh rỗng/cạnh bằng `0`; ngược lại trả trọng số chuẩn hóa `[0.0, 1.0]` từ `lpd_conf` (0.45), độ nét Laplacian (0.30), diện tích biển (0.15) và độ cân đối hình thang (0.10).

### 2.3. `src/traffic_vn/lpr/trigger.py` — `LazyLprTrigger`
- Cho phép gọi `LPD+OCR` trên `track_id` nếu:
  1. `class_id in {0, 1, 2, 3}` (đếm toàn bộ lượt quan sát này vào `eligible_track_observations`).
  2. Chưa `locked` (`CONFIRMED`) và `attempts < max_lpr_attempts` (`7`).
  3. Cooldown: `last_attempt_frame is None` *(cho phép kích hoạt ngay lần đầu vào Best-Zone kể cả `frame_idx == 0`)* hoặc `frame_idx - last_attempt_frame >= cooldown_frames` (`4`).
  4. Best-Zone Geometry Gate: điểm chân `(cx / W, y2 / H)` nằm trong ROI `(x in [0.02, 0.98], y in [0.28, 0.98])` và kích thước box đạt ngưỡng theo lớp có tỷ lệ hóa độ phân giải (`motorbike`: `w >= max(24, 0.022*W)` hoặc `h >= max(36, 0.032*H)`; `car/bus/truck`: `w >= max(48, 0.045*W)` & `h >= max(36, 0.035*H)` — vừa khớp HD `1080p` ~`42x56`/`86x60` vừa bảo toàn scale trên `640p` & `4K`).
  5. Sharpness Pre-Gate tùy chọn khi truyền `frame_bgr`.
- **Anti-Spam Accounting:** Mỗi lần `LazyLprTrigger` cấp quyền gọi LPD cho `track_id`, **tăng ngay `attempts` và cập nhật `last_attempt_frame = frame_idx`**, kể cả khi LPD trả `0` biển số hoặc dính `CV_LPR_001` (tránh lặp spam mỗi frame).

### 2.4. `src/traffic_vn/lpr/voting.py` — `TemporalPlateVoter`
- Khai báo trạng thái track `TrackPlateState` (`PENDING`, `CONFIRMED`, `UNCONFIRMED`, `locked: bool`, `flip_count: int`).
- **Quy trình gộp & CTC probability vector `(L, 37)`:**
  1. Bỏ qua quan sát rỗng (`len(text) == 0`). Ưu tiên nhóm các quan sát khớp `is_valid_vn_plate` *(nếu chưa có thì giữ tất cả quan sát không rỗng để giữ tín hiệu chờ)*.
  2. Chọn độ dài $L^*$ có tổng trọng số $w_k$ lớn nhất. **Lọc chỉ lấy các quan sát có `len(text) == L^*`** trước khi cộng dồn ma trận:
     $$S_j(c) = \sum_{k:\,|text_k| = L^*} w_k \cdot P_k(c \mid j), \quad j \in [0..L^*-1],\; c \in [0..36]$$
  3. Chuẩn hóa $S$ theo hàng và gọi `correct_plate_with_grammar(greedy_str, char_probs=S_norm)`.
  4. Tính **`consensus_ratio` theo trọng số:** $\frac{\sum_{k \in \text{valid}, text_k = \text{winner}} w_k}{\max(\sum_{k \in \text{valid}} w_k,\, 10^{-9})}$ *(chặn chia 0 khi `accumulated_valid_weight == 0`)*.
  5. **Hysteresis Lock:** Nếu chưa `locked`, chuỗi thắng khớp VN Regex, `valid_votes >= min_valid_votes` (`3`), `accumulated_valid_weight >= min_lock_weight` (`1.6`), và `consensus_ratio >= consensus_min` (`0.65`) -> chuyển `CONFIRMED`, `locked = True` (bất biến về sau).
  6. **`CV_LPR_002` Lifecycle Pruning:** Thêm `prune_stale_tracks(active_track_ids: set[int])` và `mark_exhausted_if_needed(track_id)`: khi track biến mất khỏi tracker hoặc đạt `attempts >= max_lpr_attempts` mà chưa `CONFIRMED` -> chuyển `UNCONFIRMED`, ghi log có cấu trúc `CV_LPR_002`, không xuất biển giả và giải phóng buffer lịch sử để tránh rò rỉ RAM trên video dài.

---

## 3. Hợp đồng Runtime, Cô lập License & Kiến trúc Model Nano

### 3.1. Ranh giới `AGPL-3.0` (`TID251`) & Tách `torch` khỏi `--extra cpu`
- **Các file duy nhất được import `ultralytics` (`per-file-ignores`):** `yolo_adapter.py`, `teacher_labeler.py`, `train_vehicle.py`, `train_lpd.py`, `lpd_yolo_adapter.py`.
- **`pyproject.toml` (`banned-api`) & `test_import_boundaries.py`:** Cấm runtime (`src/traffic_vn/lpr/*` trừ `lpd_yolo_adapter.py`, `tracking/*`, `detectors/onnx_adapter.py`, `rtdetr_onnx_adapter.py`) import `train_lpd` hoặc `lpd_yolo_adapter` (chỉ `eval/check_lpd_parity.py` được gọi `lpd_yolo_adapter` để so parity).
- **Cô lập `torch`:** `src/traffic_vn/lpr/ocr_model.py` (`import torch`) **chỉ** được import từ `src/traffic_vn/data_centric/train_ocr.py`, `eval/check_ocr_parity.py`, và test khi có `torch`; `lpr/__init__.py`, `ocr_onnx_adapter.py` và `pipeline.py` tuyệt đối không import `ocr_model.py` hay `torch`. Tách hàm decode pure-NumPy **`ctc_greedy_decode_with_probs`** sang module sạch `src/traffic_vn/lpr/ctc_decode.py`!

### 3.2. `ctc_decode.py` & `NanoPlateCRNN` (`ocr_model.py`)
- **`ctc_greedy_decode_with_probs(logits: np.ndarray) -> tuple[str, np.ndarray, float]`:**
  1. Nhận `logits` shape `(T, 38)` (hoặc `(1, T, 38)`). Tính `probs = softmax(logits, axis=-1)` (`0 = blank`, `1..37 = VN_OCR_ALPHABET`).
  2. Lấy `best_idx = argmax(probs, axis=-1)` tại mỗi timestep `t in 0..T-1`.
  3. Collapse các timestep kề nhau có cùng `best_idx` thành từng segment `(idx, [t0, t1))`; loại toàn bộ segment `idx == 0` (CTC blank).
  4. Với mỗi segment ký tự hợp lệ, lấy `seg_prob = probs[t0:t1, 1:38].mean(axis=0)`, chuẩn hóa `seg_prob /= max(seg_prob.sum(), 1e-9)`, ghép vào ma trận `char_probs` shape `(L, 37)` (`(0, 37)` nếu `L == 0`) cùng `mean_conf = mean(max_char_prob)`.
- **`NanoPlateCRNN` (`851,942` params, pure-PyTorch MIT/Apache-2.0):**
  - Input **`(1, 3, 40, 160)` RGB** chuẩn hóa `(rgb / 255.0 - 0.5) / 0.5`:
    - `Conv2d(3, 32, 3, stride=2, padding=1) + BN + ReLU6` -> `(B, 32, 20, 80)`
    - `DSBlock(32->64, stride=2, padding=1)` + `DSBlock(64->64, stride=1, padding=1)` -> `(B, 64, 10, 40)`
    - `DSBlock(64->128, stride=(2,1), padding=1)` + `DSBlock(128->128, stride=1, padding=1)` -> `(B, 128, 5, 40)`
    - `DSBlock(128->192, stride=(2,1), padding=1)` + `DSBlock(192->192, stride=1, padding=1)` -> `(B, 192, 3, 40)`
    - `Conv2d(192, 256, k=(3,1), stride=1, padding=0) + BN + ReLU6` -> `(B, 256, 1, 40)` -> `(B, 40, 256)`
    - `GRU(256, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.15)` -> `Linear(256, 38)` -> `(B, 40, 38)`.
  - Export ONNX static `batch=1` `(1, 3, 40, 160)` với `opset_version=17, dynamo=False` (`predict_batch` trong `OnnxPlateOcr` lặp từng mẫu nếu input shape có `bs == 1` để tương thích tuyệt đối `BiGRU` static).

### 3.3. Adapters & Runtime Error Gates (`CV_MODEL_001`, `CV_MODEL_005`, `CV_LPR_001`, `CV_LPR_002`)
- **Kiểm tra thất bại nhanh (`fail-fast`) lúc khởi tạo:**
  - `OnnxLpdPoseDetector`, `OnnxPlateOcr`, `YOLO11nPoseLpdDetector`: kiểm file tồn tại (`CV_MODEL_001`), kiểm ngân sách `check_nano_budget` (`<= 3,000,000` cho LPD, `max_params=2_000_000` cho OCR, `<= 12.5 MiB` ONNX -> `CV_MODEL_005`), và kiểm khớp schema tensor đầu ra `(1, 18, N)` / `(1, 6, N)` / `(1, 40, 38)` (`CV_MODEL_001`).
  - `detectors/onnx_adapter.py` mở rộng `class_mode: Literal["auto", "coco", "canonical", "lpd"]` để `decode_yolo_onnx_output` và `eval/det_metrics.py` hỗ trợ sòng phẳng box baseline 2 lớp `(1, 6, 3549)` (`LpD`, `LpV`).
- **`LprCascade` (`src/traffic_vn/lpr/pipeline.py`):**
  - Với mỗi track được `LazyLprTrigger` chọn: cắt vùng xe mở rộng 8% padding, gọi `OnnxLpdPoseDetector`; lặp qua tối đa top-2 biển số theo `conf`, gọi `warp_plate_4corner` bọc `try ... except AppError as exc:` (nếu `exc.code == ErrorCode.CV_LPR_001` -> ghi log có cấu trúc và bỏ qua biển lỗi đó, **không** sập frame loop), đưa qua `OnnxPlateOcr` + `compute_plate_quality`, cập nhật `TemporalPlateVoter`, rồi gọi `prune_stale_tracks(active_ids)`.

---

## 4. QA Gate Đĩa, Huấn luyện Offline & Kiểm chứng 7 Lớp

### 4.1. Mở rộng `qa_gate.py` & Chế tạo `lpd_box_view/` an toàn
- Bổ sung vào `src/traffic_vn/data_centric/qa_gate.py`:
  - **`verify_lpd_dataset(dataset_dir: Path) -> list[PlateCornerSample]`:** kiểm tra `manifest.json`, `dataset.yaml`, sự tồn tại thực tế trên đĩa của mọi ảnh + file nhãn `.txt`, định dạng 17 cột (`cls x y w h` + `4×(kx, ky, vis)`), kiểm `pHash/SHA-256` bằng `verify_lpd_manifest`.
  - **`verify_lpr_dataset(dataset_dir: Path) -> list[LprCropSample]`:** kiểm tra `manifest.json`, sự tồn tại thực tế của mọi ảnh crop trên đĩa và `verify_lpr_manifest`.
  - Nối cả 2 kiểm tra (khi thư mục tồn tại, giống `vn_vehicle_ft`) vào `--all` (`qa_gate --all`).
- **`train_lpd.py` & `train_ocr.py`:**
  - `train_lpd.py` (`--mode pose` / `--mode box`): gọi `verify_lpd_dataset` trước epoch 1; ở `--mode box`, tạo nguyên khối nguyên tử `data/prepared/lpd_box_view/` (chỉ symlink `images/`, viết `labels/` 5 cột từ đúng tập `manifest.json` đã kiểm chứng, `dataset.yaml` 2 lớp `LpD`/`LpV` **không** chứa `kpt_shape`/`flip_idx`). Giải quyết `project_dir = Path(cfg.project).resolve()`.
  - `train_ocr.py`: gọi `verify_lpr_dataset` trước epoch 1; đọc crop BGR -> `preprocess_lpr_crop(..., mode=cfg.preprocess)` -> convert **BGR -> RGB** -> `[-1, 1]`; train FP32 `CTCLoss(blank=0, zero_infinity=True)` trên `RTX 5060`; lưu checkpoint theo best `val_exact_match` và export ONNX + kiểm `check_nano_budget`.

### 4.2. Cổng Parity & Ablation Matrix (`eval/`)
1. `eval/check_lpd_parity.py` (`--images-dir data/prepared/lpd/images/val --limit 50`): `recall >= 0.98`, `prec >= 0.98`, `cls >= 0.995`, `mean_iou >= 0.98`, `mean_kpt_err_px <= 1.5` trên `CPU` & `CUDA` -> `eval/results/M3_lpd_onnx_parity.json`.
2. `eval/check_ocr_parity.py` (`200` ảnh `data/prepared/lpr/images/val` qua `manifest.json`): `exact_text_agreement >= 0.995`, `max_abs_logit_diff <= 1e-2` trên `CPU` & `CUDA` -> `eval/results/M3_ocr_onnx_parity.json`.
3. `eval/bench_m3_lpr.py`:
   - `M3_lpd_ablation.json`: `YOLO11n Box Baseline` vs `YOLO11n-pose 4-Corner` trên `data/prepared/lpd` val (`mAP50 LpD`, `mAP50 LpV`, `mAP50-95`, normalized 4-corner Euclidean error, FPS / latency).
   - `M3_lpr_ablation.json`:
     - Static `LPR val (1,292)`: `raw_resize` vs `split_2line` vs `split_2line + VN grammar`.
     - **Perspective Tilt Stress-Test (`±25°`):** đặt biển `LPR val` lên canvas có viền đệm chống cắt góc qua phép biến đổi phối cảnh biết trước 4 góc đích, chạy **chính `OnnxLpdPoseDetector`** thu 4 góc dự đoán vs axis bbox ngoại tiếp -> so sánh `axis_crop + OCR` vs `4corner_warp + split_2line + OCR` (đo sòng phẳng cả chuỗi LPD+Warp+OCR dưới góc nghiêng).
     - **Multi-Frame Track Voting Stress-Test:** tạo dãy 7 khung hình nhiễu (mờ chuyển động nhẹ/lệch sáng/sai 1 ký tự ngẫu nhiên) theo chuỗi track -> so sánh `single_frame` vs `quality_weighted_temporal_voting` (`Exact Match`, `VN-Regex Valid Rate`, `Flip Rate`).
   - `M3_vn_lpr_proxy.json`: End-to-End `YOLO11n_vn_e1` + `PerspectiveCBIoUTracker` + `LprCascade` trên 4 clip val/test VN (`lazy_lpr_call_reduction_pct`, `single_frame_regex_valid_rate` vs `temporal_voting_regex_valid_rate`, `lpr_consensus_flip_rate`, FPS/VRAM).

### 4.3. Kế hoạch Kiểm chứng 7 Lớp (`M3`)
- **Layer 1–2:** `ruff format --check`, `ruff check` (`TID251` mở rộng cho `train_lpd.py`, `lpd_yolo_adapter.py`, `teacher_labeler.py`, `train_vehicle.py`, `yolo_adapter.py`), `mypy --strict`, `tests/unit/test_import_boundaries.py`.
- **Layer 3 (Unit + Property CPU-CI `< 15s`):**
  - `test_lpr_grammar_rectify.py`: CW ordering, `CV_LPR_001` cho đa giác tự cắt/suy biến, tách 2 dòng không rách chữ, ghép ngang `(40, 160, 3)` BGR -> RGB chuẩn hóa, confusion correction (`D/Đ/TĐ/0/8/5`) + regex VN.
  - `test_lpr_trigger_voting.py`: Lazy trigger Best-Zone + frame-0 cooldown + resolution-aware box floor + early-exit lock + `call_reduction_rate`, Temporal Voting length filtering + weighted consensus lock + `prune_stale_tracks` phát `CV_LPR_002`.
  - `test_m3_properties.py` (`hypothesis`): bất biến output `(40, 160, 3) uint8` của `warp_plate_4corner`, idempotence của `correct_plate_with_grammar`, và monotonic lock bất biến sau `CONFIRMED`.
  - `test_lpd_and_ocr_onnx.py`: ONNX graph thật qua `onnx.helper` kiểm thử cả `OnnxLpdPoseDetector` (`(1, 18, N)` & `(1, 6, N)`), `ctc_decode.py`, `OnnxPlateOcr` (`(1, 40, 38)`), `LprCascade` trên frame/track tổng hợp, và bắt lỗi `CV_MODEL_001` / `CV_MODEL_005` / `CV_LPR_001`.
- **Layer 5–6:** `./ops/verify.sh`, `qa_gate --all --require-m2`, `tests/integration/test_m1_smoke.py` + `tests/integration/test_m3_smoke.py`.
