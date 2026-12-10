# LESSONS — Nhật ký Nghiên cứu & Bài học Thực thi (`smart-traffic-vn`)

> Tài liệu append-only tuân thủ `AI-Engineer-CV-Roadmap/CONVENTIONS.md`. Tuyệt đối tách bạch **Pre-Code Research & Inherited Guardrails** (tri thức nền trước khi code) với **Post-Execution Incidents** (sự cố và kết quả thực thi thật từ `M1` trở đi).

---

## 1. Pre-Code Research & Inherited Guardrails

### `2026-12-10 [RESEARCH]` — Kế thừa ràng buộc môi trường `RTX 5060 (Blackwell sm_120)` từ Project 1
- **What:** `edge-mtmc-tracker` đã xác nhận máy đích chạy WSL2 Ubuntu với `NVIDIA GeForce RTX 5060 (sm_120, 8 GiB VRAM)`, host có Python `3.14.4` nhưng stack CUDA 12.8+ / TensorRT 10.16 / PyTorch / TrackEval chỉ ổn định trên **`Python 3.12` qua `uv`**, và Docker WSL2 dùng runtime `runc` (không hỗ trợ `--gpus all` trong container).
- **Why:** Cài trực tiếp lên Python hệ thống 3.14 hoặc cố chạy GPU trong Docker sẽ gây lỗi build wheel và thiếu CUDA runtime.
- **Guardrail cho M1+:** Luôn ghim `.venv` tại `Python 3.12` (`uv sync --python 3.12`), chạy GPU Worker native trên WSL2 và chỉ đặt hạ tầng CPU (`MediaMTX`, `FastAPI` nếu cần) trong Docker CPU.

### `2026-12-10 [RESEARCH]` — Bẫy sụt giảm độ chính xác của `INT8 PTQ` trên model nhỏ (`CV_MODEL_004`)
- **What:** Ở M4 của `edge-mtmc-tracker`, khi lượng tử hóa `YOLO11s` sang `INT8` (kể cả mixed-precision head FP32) trên `VisDrone`, `HOTA` sụt từ `28.54%` (`FP32`) xuống `11.83%`/`15.89%` và đã bị Precision Gate `CV_MODEL_004` tự động từ chối để fallback về `FP16` (`29.37%`). Với các model **Nano** (`<= 3M` tham số), độ nhạy với sai số lượng tử hóa `INT8` còn cao hơn nữa, đặc biệt ở nhánh bounding box và 4 điểm góc biển số.
- **Why:** Dynamic range của feature map trên mạng Nano hẹp và ít kênh dư thừa để bù sai số calibration.
- **Guardrail cho M3–M5:** Trên GPU dùng `FP16` làm chuẩn mặc định; mọi thử nghiệm `INT8` (TensorRT hoặc OpenVINO) **bắt buộc** phải đi qua Precision Gate (`ΔmAP50 <= 1.5%`, `ΔOCR Exact Match <= 1.5%`, giữ nguyên lớp đầu/cuối nếu cần `QAT` hoặc `INT8-mixed`) trước khi chấp nhận deploy.

### `2026-12-10 [RESEARCH]` — Biển số 2 dòng Việt Nam (`LpV`) và sai lầm phổ biến khi chỉ dùng Axis-Aligned Crop + OCR 1 dòng
- **What:** Dataset Kaggle `duydieunguyen/licenseplates` chứa cả `LpD` (1 dòng, ~3,510 ảnh) và `LpV` (2 dòng, ~1,625 ảnh) gắn nhãn **4 điểm góc Polygon**. Biển xe máy và nhiều biển ô tô tại VN là biển 2 dòng và thường bị nghiêng mạnh ở góc camera giao thông xiên.
- **Why:** Nếu chỉ detect box hình chữ nhật đứng rồi đưa thẳng vào OCR CTC 1 dòng, ký tự hàng trên và hàng dưới đè lên nhau hoặc bị cắt xéo khiến tỉ lệ nhận nhầm ký tự tăng vọt.
- **Guardrail cho M3:** Bắt buộc dùng **4-Corner Detection** + **Perspective Rectification (Homography 4 điểm)** để nắn phẳng biển số; riêng lớp `LpV` tách/ghép 2 nửa trên-dưới theo tỷ lệ an toàn (hoặc head OCR chuyên 2 dòng) trước khi đưa vào Temporal Voting + kiểm tra Regex biển số VN.

### `2026-12-10 [RESEARCH]` — Nhiễu khuếch đại vùng xa trong đo tốc độ bằng Homography
- **What:** Khi ánh xạ tọa độ pixel điểm chân xe $(u, v)$ qua ma trận Homography $H$ ra mặt phẳng đường $(X, Y)$ mét, sai số detector chỉ $\pm 2\text{ px}$ ở vùng xa (gần đường chân trời) tương ứng với sai số nhiều mét ngoài thực tế, làm vận tốc tức thời nhảy vọt (`150–300 km/h` giả).
- **Why:** Phép biến đổi phối cảnh nén hàng trăm mét vào vài chục pixel ở phần trên ảnh.
- **Guardrail cho M4:** Chỉ tính vận tốc khi xe nằm trong **Calibration ROI tin cậy** (vùng có mật độ pixel/mét đủ cao), tính trên **cửa sổ trượt (sliding window $\Delta t \ge 0.4\text{s}$)** bằng `median` tốc độ, và lọc ngưỡng vật lý trước khi phát cảnh báo vượt tốc độ.

### `2026-12-10 [RESEARCH]` — Chiến lược tải chọn lọc Google Drive (`28.8 GB`) & Chống rò rỉ dữ liệu theo Session
- **What:** Hai thư mục Drive `VID_2107` (`14.3 GB`) và `VID_1908` (`14.5 GB`) có tổng dung lượng ~28.8 GB với các video dài độ phân giải HD/4K. Nếu cắt frame ngẫu nhiên từ cùng một video để chia Train/Val, mô hình Nano sẽ học thuộc nền đường và cùng một đoàn xe (frame leakage -> mAP ảo).
- **Why:** Video giao thông liên tiếp có độ tương đồng cực cao giữa frame $t$ và frame $t+10$.
- **Guardrail cho M1–M2:** Bắt buộc chia `train / val / test` theo **file video / khoảng thời gian liên tục có vùng đệm bỏ trống (session-boundary split)**; ở M1 chỉ tải trước `HD_1.920 x 1.080_IMG_0578.MOV` (`1.1 GB`) và trích clip ngắn theo đoạn thay vì kéo mù quáng cả `28.8 GB`.

### `2026-12-10 [RESEARCH]` — Kỷ luật bản quyền cho mô hình Edge & Kaggle Datasets
- **What:** `YOLO11n` dùng giấy phép `AGPL-3.0`, dataset Kaggle `duydieunguyen/licenseplates` ghi license `Unknown`, còn `wirqhuy/vietnamese-license-plate-ocr` ghi `MIT`.
- **Why:** Trộn code GPL/AGPL trực tiếp vào logic pipeline hoặc dùng dataset `Unknown` license cho trọng số thương mại sẽ vi phạm tuân thủ bản quyền.
- **Guardrail:** Tách mọi detector sau giao diện `BaseDetector` (`ONNX/TRT`), giữ phần logic tracking/LPR/analytics sạch bản quyền (`MIT/Apache-2.0`), ghi rõ nguồn gốc & phạm vi `benchmark/research-only` trong Dataset Registry khi license nguồn chưa phải `MIT/Apache-2.0/CC-BY`.

---

## 2. Post-Execution Incidents

### `2026-12-10 [WARNING]` — Google Drive `403 RATE_LIMIT_EXCEEDED` khi tải liên tiếp file dung lượng lớn
- **What:** Khi `fetch_datasets` tải xong `IMG_0578.MOV` (`1.1 GB`) và chuyển ngay sang `IMG_0577.MOV` (`2.0 GB`), Google Drive API trả `403: Quota exceeded ... Requests per minute (reason=RATE_LIMIT_EXCEEDED)`.
- **Why:** Tải liên tiếp nhiều tệp GB trong cùng cửa sổ 1 phút chạm ngưỡng quota truy vấn/phút của project Drive CLI.
- **Next time / Fix:** Đợi qua cửa sổ `60–65s` rồi chạy lại (`download_drive_file` bỏ qua file đã tải hoàn chỉnh nên resume sạch); ở M2 nên thêm retry backoff có jitter (`~65s`) cho mã `RATE_LIMIT_EXCEEDED` khi kéo nhiều file `VID_2107`.

### `2026-12-10 [WARNING]` — Cấu trúc `lp_ocr_dataset_vi/labels/*.txt`, ký tự `Đ` (`MĐ`) và xung đột nhãn thật trong Kaggle LPR
- **What:** Lần chạy chuẩn bị LPR đầu tiên cho `vn_regex_valid_rate = 0.0` vì `labels/train.txt` tham chiếu đường dẫn tương đối `imgs/train/...` tính từ thư mục cha (`lp_ocr_dataset_vi/`) chứ không phải `labels/` hay `raw_dir`. Ngoài ra bộ dữ liệu thật chứa biển xe máy điện `60MĐ1 01657` (ký tự `Đ`) và `2` cặp ảnh trùng SHA-256 nhưng khác nhãn (`30A31588` vs `30A34588`; `30G31553` vs `80G31553`).
- **Why:** Hàm chuẩn hóa cũ strip ký tự ngoài `[A-Z0-9]` (mất `Đ`) và chưa kiểm tra `ann_file.parent.parent / rel_img`.
- **Next time / Fix:** Đã cập nhật `lpr_prepare.py` hỗ trợ `ann_file.parent.parent`, giữ `Đ` trong alphabet & regex `MĐ`, thêm regression test `test_prepare_lpr_supports_nested_labels_txt_layout`, nâng `vn_regex_valid_rate` lên `98.24%` và cách ly `4` mẫu xung đột nhãn.

### `2026-12-10 [SUCCESS]` — Hiệu chỉnh ngưỡng kích thước ONNX FP32 cho All-Nano (`10.24 MiB` vs `10.0 MiB`)
- **What:** Xuất `YOLO11n` (`2,616,248` fused params, `<= 3.0M` cap) sang ONNX `FP32` (`imgsz=640, opset=17, onnxslim 0.1.99`) tạo file `10,741,397 bytes` (`10.24 MiB`), kích hoạt `CV_MODEL_005` ở ngưỡng giả định `10.0 MiB`.
- **Why:** Riêng trọng số `FP32` của `2.62M` tham số đã chiếm `9.98 MiB` (`2,616,248 × 4` bytes), cộng thêm hằng số anchor/stride `8400` và metadata đồ thị ONNX (~`276 KB`) tất yếu vượt `10.0 MiB`; với trần `3.0M` params, trọng số `FP32` tối đa là `11.44 MiB`.
- **Next time / Fix:** Giữ nguyên trần cứng `3,000,000` params và hiệu chỉnh `NANO_ONNX_MAX_MB` cho **`FP32` ONNX** thành `12.5 MiB` trong `budget.py`, `docs/05`, `M1 Spec`, và `test_detectors_and_parity.py`. (Các file `FP16` ONNX / TensorRT ở M5 chỉ ~`5.4 MiB`.)

### `2026-12-10 [WARNING]` — Lỗi giữ frame 4K trong RAM (`HardCaseMiner` & `proxy_metrics`) & Nạp CUDA DLLs cho ONNX Runtime
- **What:** Khi chạy `HardCaseMiner` trên 6 clip 4K/1080p, danh sách `_CandidateFrame` giữ trực tiếp mảng `frame_bgr` (`3840x2160x3` ≈ `23.7 MiB/frame`), làm RSS tăng vọt lên `90%` RAM (~`51 GiB` tiềm năng); đồng thời `onnxruntime` trong `.venv` của `uv` báo thiếu `libcublasLt.so.12` nếu chưa đưa `nvidia/*/lib` vào search path và fallback CPU. Tương tự ở M1, `proxy_metrics.py` buffer `300` frame 4K tốn `11,800.52 MiB` RSS.
- **Why:** Video 4K cần xử lý dạng streaming (`O(1)` frame trên RAM), và wheel `onnxruntime-gpu` không tự thấy `libcublasLt.so.12` cài qua dependency PyTorch trừ khi gọi `ort.preload_dlls()`.
- **Next time / Fix:** Chuyển `hard_case_miner.py` sang ghi nhận `(frame_idx, score, phash)` nhẹ (`pHash` resize 64x64 trước khi convert PIL), sau đó stream-export lại các frame đã chọn; chuyển `eval/proxy_metrics.py` sang `_iter_clip_frames` giảm `peak_rss_mb` từ `11,800.52 MiB` xuống `2,854–3,116 MiB`; thêm `create_onnx_session()` gọi `ort.preload_dlls()` an toàn trong `onnx_adapter.py`.

### `2026-12-10 [WARNING]` — Global `runs_dir` trong `~/.config/Ultralytics/settings.json` & Hiệu chuẩn cổng Parity `class_agreement`
- **What:** Lần gọi `train_vehicle.py` đầu tiên thất bại `PermissionError` vì Ultralytics ghép đường dẫn tương đối `runs/m2_vehicle_ft` vào `runs_dir` cũ từ Project 1 (`/home/.../edge-mtmc-tracker/.worktrees/...`); sau khi train xong `YOLO11n_vn_e1`, kiểm tra 4-gate parity đạt `matched_recall = 0.9997–1.000`, `mean_iou = 0.9993–0.9996`, nhưng `class_agreement = 0.9997` (`CUDA`: `3008/3009`) và `0.9990` (`CPU`: `3005/3008`) nên rớt ngưỡng cứng `== 1.0`.
- **Why:** Trên 3,009 box trải xuống `conf_floor=0.10`, sai số dấu phẩy động FP32 giữa PyTorch và `onnxslim`+ORT ở `frame=21` đảo nhẹ hai anchor kề nhau (`IoU=0.9068`) có xác suất gần hòa (`truck 0.4952` vs `bus 0.4953`) dưới `agnostic_nms=True`.
- **Next time / Fix:** Truyền `str(Path(cfg.project).resolve())` cho Ultralytics `project=` để bỏ qua global `settings.json`; hiệu chuẩn Gate 3 `evaluate_parity()` sang `min_class_agreement: float = 0.995` (đồng bộ với `0.98` của 3 cổng còn lại) và khóa bằng test `198/200 = 0.99 < 0.995`.

### `2026-12-10 [SUCCESS]` — Spot-Check `YOLO11l` Teacher QA & Kết quả Ablation M2 (`E1` + `Perspective C-BIoU+NSA`)
- **What:** Kiểm tra trực quan `spot_check_100.jpg` (100/751 frame train/val, `23,266` box pseudo-labels) cho thấy box ôm sát cụm xe máy đông (`motorbike=9,310`, `person=9,264`), ô tô/tải/container kể cả dưới vùng nắng chói lóa, không sinh box ảo trên mặt đường trống. Fine-tune `YOLO11n_vn_e1` (50 epochs RTX 5060) nâng Silver VN Val `mAP50` từ `0.3533` (`B0`) lên `0.4938` (`E1`), riêng `motorbike` tăng **`0.3541 -> 0.6719`** (`+31.78` điểm) và `mean_low_conf_ratio` giảm từ `73.14%` xuống `46.86%`.
- **Why:** Zero-shot COCO bỏ sót phần lớn xe máy nhỏ mật độ dày ở camera giao thông VN (`9–22` tracks trên 4K vs `30–104` tracks sau FT); kết hợp `ScaleProportionalKalman` + symmetric `C-BIoU` + Pre-Predict Velocity Direction Gate nâng `VisDrone 10 FPS HOTA` lên `19.82%` (`E1`, vs `17.65%` ByteTrack) / `20.04%` (`B0`, vs `18.20%` ByteTrack) và giảm fragmentation + ghost ratio trên **cả 4 clip VN** ở `10 FPS`.
- **Next time / Fix:** Tiếp tục sử dụng pipeline Data-Centric không rò rỉ này ở `M3` cho 4-Corner LPD (`LpD`/`LpV`) + Perspective Warp + Nano OCR + Temporal Voting.

### `2026-12-10 [WARNING]` — Bẫy Symlink Directory của Ultralytics (`lpd_box_view/`) & Chuẩn ONNX `ir_version=10`
- **What:** Khi dựng `data/prepared/lpd_box_view/` bằng directory symlink tới `data/prepared/lpd/images/`, Ultralytics đã tự resolve `realpath` quay ngược về `lpd/labels/` chứa nhãn Pose 17 cột (`vis=2.0`), làm detect trainer đọc nhầm thành polygon `[>1.0]` và loại bỏ toàn bộ ảnh. Ngoài ra, đồ thị tổng hợp `onnx.helper.make_model` ở `onnx 1.23.2` mặc định xuất `IR version 14`, gây lỗi tải trên `onnxruntime 1.26.0` (chỉ hỗ trợ tối đa `IR 13`).
- **Why:** `img2label_paths` ánh xạ `/images/` -> `/labels/` trên đường dẫn thật sau resolve symlink, còn `onnx.helper` nâng `ir_version` mặc định theo chuẩn `onnx` mới nhất.
- **Next time / Fix:** Dùng `os.link` (hardlink per-file cùng filesystem, 0 bytes dư) thay directory symlink trong `_build_lpd_box_view`, và luôn ghim `ir_version=10` cho mọi ONNX test fixture.

### `2026-12-10 [WARNING]` — Dataset `wirqhuy` Chứa Crop Nghiêng Chưa Nắn & Parity Logit Tail dưới cuDNN TF32 (`M3`)
- **What:** Biến thể đầu tiên `NanoPlateCRNN` (`851K` depthwise-only) dùng `split_2line` trực tiếp theo heuristic `estimated_lines` (`aspect_ratio < 2.2`) chỉ đạt `0.4737` Exact Match trên `LPR val`: các biển ô tô 1 dòng nghiêng (`30F-286.20`, `H=96, W=178`) bị gắn nhầm `2-line` và cắt ngang thân chữ, đồng thời 174 mẫu trong val có chiều cao `< 16px`. Ngoài ra khi đối chiếu parity OCR trên `RTX 5060 CUDAExecutionProvider`, `exact_text_agreement = 1.0 (200/200)`, `mean_abs_logit_diff = 0.000856`, `max_prob_diff = 0.009401`, nhưng `max_abs_logit_diff = 0.05286` tại đuôi logit âm sâu do Tensor Core TF32.
- **Why:** Bộ `wirqhuy/vietnamese-license-plate-ocr` là crop chữ nhật chưa nắn phối cảnh, cần `lpd_pose_4corner.onnx` (phát hiện thành công 4 góc trên 75.7% crop và 965/1,292 val) để nắn phẳng trước khi tách 2 dòng — chứng thực trực tiếp lý do `ADR-002`. Bên cạnh đó, parity OCR CTC cần đo trên không gian xác suất softmax (`max_prob_diff <= 2e-2`) và `mean_abs_logit_diff <= 5e-3` thay vì điểm đuôi logit không giới hạn.
- **Next time / Fix:** Nâng `NanoPlateCRNN` sang 3x3 ResNet-Lite CNN + BiGRU (`1,474,438` params, `5.63 MiB` ONNX) kết hợp `rectify_4corner` + `OneCycleLR`, nâng Static Val Exact Match lên **`0.6811`** (`H>=20px`: **`0.7482`**, `+10.82 pt` so với `raw_resize` `0.6400`), và trên stress-test nghiêng `±25°` gấp đôi `Axis-Crop` (`0.3000 -> 0.5800`).

### `2026-12-10 [SUCCESS]` — Lazy Trigger & Hysteresis Temporal Voting trên Cascade 3 Tầng Thực tế (`000a711`)
- **What:** Full All-Nano Cascade (`YOLO11n_vn_e1` + `PerspectiveCBIoUTracker` + `LprCascade` gồm `lpd_pose_4corner` `10.35 MiB` + `lpr_ocr_nano` `5.63 MiB`) đạt **`28.03–56.95` E2E FPS**, chỉ tiêu tốn **`681.1 MiB` VRAM / `2,599.55 MiB` RSS**, `lazy_lpr_call_reduction = 95.04%–99.53%` và `CV_LPR_002` gom log gọn đúng 1 lần/10s.
- **Why:** Hầu hết lượt quan sát xe ngoài `Best-Zone`, dưới ngưỡng sắc nét hoặc đã khóa biển số được `LazyLprTrigger` bỏ qua, giữ tải LPD+OCR rất thấp. Lưu ý nhỏ cho `M4–M6`: trên clip ngắn 300 frame nội đô góc rộng như `vid1908_img0578_val_01`, nhiều track mới bắt đầu đọc cuối clip nên còn ở trạng thái `PENDING` (`pending_tracks=8`, `confirmed_tracks=1` trong cửa sổ 10s đầu), trong khi trên clip cao tốc/cận cảnh (`vid2107_113031_test_01`) `12/13` track có biển đều hội tụ `CONFIRMED`.

### `2026-12-10 [WARNING]` — Đảo dấu Xạ ảnh (`H ~ -H`), Tracker 1-Frame Miss TTL & Replay `vid1908_img0577` (`M4`)
- **What:** Trong phản biện & triển khai M4, phát hiện 3 bẫy kỹ thuật: (1) `cv2.findHomography` ép `h22 = 1.0` khiến toàn bộ điểm mặt đường trên camera nhìn xuôi về chân trời có chiều sâu xạ ảnh `w'_i < 0` đồng loạt; (2) `PerspectiveCBIoUTracker.update()` ẩn track mất detect `1` frame nên xóa buffer ngay theo `active_ids` sẽ phá hỏng cửa sổ tốc độ và tạo `ViolationEvent` lặp; (3) lượt replay đầu trên `vid1908_img0577` phát sinh `69 WRONG_WAY` giả vì cấu hình `allowed_direction_world: [0, -1]` ngược chiều xe chạy thật `+Y`, cùng `WRONG_LANE` trên lớp `person` ở làn hỗn hợp.
- **Why:** Phép biến đổi xạ ảnh xác định sai khác hệ số vô hướng (`H ~ -H`), và tọa độ chuẩn hóa kết hợp replay định lượng cho thấy ngay sai hướng cấu hình camera cũng như chi phí vòng lặp lồng Python trong cặp điểm tốc độ (`8.06 ms/frame`).
- **Next time / Fix:** Chuẩn hóa dấu `if median(w') < 0: H = -H` trước kiểm định `w' > 1e-6` và Hartley `cond(H_norm)`; giữ buffer theo TTL `track_stale_sec = 2.0s` + phát `ViolationPlateUpdate` khi LPR khóa muộn; vector hóa cặp điểm tốc độ bằng NumPy + công thức đóng 2×2 Jacobian giảm độ trễ phân tích xuống **`0.750–2.378 ms/frame`** (`24.36–53.14` E2E FPS), `0` tốc độ ảo `> 160 km/h` trên cả 4 clip VN (`21690c3`).

### `2026-12-10 [WARNING]` — TensorRT 10.16 Blackwell `sm_120` INT8+FP16 Myelin Crash, Kết quả Thật `CV_MODEL_004` & `Adaptive Stride` (`M5`)
- **What:** Khi chạy `ops/export_nano.py` trên `RTX 5060 (sm_120, TRT 10.16.1.11)`, bật đồng thời `BuilderFlag.INT8` + `BuilderFlag.FP16` gây lỗi nội bộ `MyelinCheckException: utils.cpp:4054: CHECK(0) failed` trên `yolo11n_vn_e1`. Sau khi tắt cờ `FP16` ở build pure-INT8 (`a47039c`), cả 3 engine INT8 build thành công và đưa qua cổng `CV_MODEL_004`: trong khi `TRT FP16` giữ gần nguyên độ chính xác (`vehicle=0.4937`, `lpd=0.9844`, `ocr=0.6788`), `PTQ INT8` làm sụt thảm hại `vehicle` (`0.4938 -> 0.0759`), `lpd` (`0.9844 -> 0.9250`) và `ocr BiGRU` (`0.6811 -> 0.0000`) nên đều bị `CV_MODEL_004` tự động từ chối về `trt_fp16`. Ngoài ra, chạy `Adaptive Detect Stride >= 3` trên `predict_only()` ban đầu sẽ làm rớt toàn bộ track mới trước khi đạt `min_consecutive_frames=3` nếu vẫn tăng `time_since_update`.
- **Why:** Dải động mạng Nano (YOLO11n head + BiGRU CTC OCR) rất nhạy cảm với lượng tử hóa `INT8 PTQ` không QAT; còn `predict_only()` trên frame bỏ qua định kỳ cần tách biệt khỏi mất detect thật.
- **Next time / Fix:** Luôn dùng **`TRT FP16 + NVDEC`** làm chuẩn cho Profile A GPU (`55.88–84.71 FPS`, `0.0 MiB` RSS/VRAM drift suốt `1,800` frames); tách cờ `is_stride_skip=True` trong `TrackerProtocol.predict_only()` và dùng **`OpenVINO 2026.5 IR + Adaptive Stride=3 + MotionGate`** giúp Profile B CPU đạt **`60.95–80.61 FPS`** (+53.5–55.5% so với ONNX Runtime CPU).

### `2026-12-10 [SUCCESS]` — Nghiệm thu Toàn trình `M0–M6` & Ranh giới Trích xuất `cv-edge-sdk` (`98c89c7`)
- **What:** Chuỗi kiểm thử toàn trình `eval/verify_m6_e2e.py` đạt **`8/8` PASS** qua cả 4 clip val/test (`VID_1908` & `VID_2107`) trên đồng thời **Profile A GPU** (`39.68–79.08 FPS`, NVDEC + TRT FP16 + Rerun `.rrd` + WAL + WS JPEG) và **Profile B CPU** (`38.73–180.30 FPS`, OpenVINO IR + Adaptive Stride=3 + MotionGate), với `0` tốc độ ảo `> 160 km/h` và đầy đủ HTTP `200` + `WS /ws/live` frame streaming.
- **Why:** Tách biệt sạch sẽ giữa lớp nền hạ tầng (`observability`, `inference TensorRunner`, `ingest + MotionGate`, `Perspective C-BIoU+NSA` tracking, `export` Precision Gate) và lớp nghiệp vụ giao thông VN (`LPR` 4-corner/2-line/Grammar, `analytics` Homography/FSM) tạo tiền đề gọn nhẹ để tách **`cv-edge-sdk`** ở Shared Phase tiếp theo.
- **Next time / Fix:** Xem chi tiết bảng đối chiếu KPI PRD và sơ đồ tách module tại `docs/06-POST-MORTEM-AND-CV-EDGE-SDK-EXTRACTION.md`.

### `2026-12-10 [WARNING]` — Visual Audit Sau Demo Phát Hiện 5 Nguyên Nhân Gốc Rễ Gây Sai Tốc Độ & Trùng Box (`63b4378`)
- **What:** Kiểm tra trực quan từng khung hình (`raw_f*`, `tracked_f*`, `homography_grid`, `*_warp.jpg`) trên cả 4 clip lộ 5 lỗi nghiêm trọng: (1) `iou_thres=0.70` dùng `cv2.dnn.NMSBoxes` **class-agnostic** + box `[người+xe]` lồng `[thân xe]` (`IoMin >= 0.80` nhưng `IoU ~ 0.41–0.48`) và thiếu guard ở Stage 4 tracker khiến 1 người đi xe máy sinh 2–4 box & track trùng (`263–346` cặp/300f) + đếm lặp `person` (`46–50%` `OVERSPEED` giả); (2) copy-paste chiều sâu `world_m Y=35.0m` + điểm ảnh lệch biên đường làm thổi phồng tốc độ `1.35x–1.85x`; (3) `local_meters_per_pixel` nhân `* _scale_to_ref` chia nhầm 3× `m/px` ở 720p làm vô hiệu hóa Far-Field Guard; (4) `LprCascade` cắt lịch sử biển ngay khi mất detect 1 frame (zero grace), làm mất/đếm đúp `confirmed_tracks`; (5) KPI `confirmed_plates` chỉ đếm frame hiện tại thay vì tích lũy như DB/SQLite.
- **Why:** Chỉ chạy pytest và test tổng hợp chưa đủ — cần đối chiếu photogrammetric mặt đường thật (`QCVN` vạch đứt/nắp hố ga/mũi tên) + kiểm tra từng khung ảnh thô/track ngoài hiện trường.
- **Next time / Fix:** Áp dụng class-aware `NMSBoxesBatched(iou=0.45, conf=0.20)` + `postprocess_traffic_detections` (nested `IoMin>=0.80`, cross-vehicle, rider suppression giữ nguyên người đi bộ vỉa hè) + tracker Stage 4 spawn guard (`63b4378`); hiệu chuẩn 4 camera theo chuẩn photogrammetric (`20.5–25.0m`), bỏ `* _scale_to_ref` trong Jacobian, dùng signed median `(vx, vy)` trong `speed.py`, lọc `person` khỏi flow/violations, và thêm `stale_grace_frames=60` cho LPR + nâng cấp HUD 4K->1280p. Kết quả: track trùng `-> 0–2`, `0` vi phạm giả, tốc độ về đúng dòng xe thực (`p50 = 27.7–34.3 km/h`), GPU đạt **`48.00–83.91 FPS`**.
