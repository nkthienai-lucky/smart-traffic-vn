# M6 Design Spec — Full 4-Clip E2E Verification, Quantitative Post-Mortem & `cv-edge-sdk` Extraction Blueprint (`smart-traffic-vn`)

- **Ngày lập:** `2026-12-10`
- **Trạng thái:** `Spec Ready`
- **Phạm vi Milestone:** `M6` — Nghiệm thu toàn trình End-to-End cho dự án `smart-traffic-vn` trên cả 4 clip thực địa `VID_2107` / `VID_1908` qua đầy đủ chuỗi **Ingest -> Detector -> Perspective Tracker -> Lazy 4-Corner LPD + Warp + OCR Temporal Voting -> Homography Speed/Flow/Violation FSM -> SQLite WAL + Rerun `.rrd` + FastAPI Live REST/WS**, đồng thời tổng kết **Post-Mortem Audit** đối chiếu KPI từ `M0–M6` và chốt danh mục trích xuất cho **`cv-edge-sdk`** (Shared Phase sau Project 2).

---

## 1. Kiến trúc Kiểm chứng Toàn trình (`eval/verify_m6_e2e.py` & `tests/integration/test_m6_e2e.py`)

### 1.1. 4 Clip Thực địa & 2 Hardware Profiles
Chạy `run_edge_pipeline_on_source(..., store=store, hub=hub, encode_hud_jpeg=True)` cho cả 4 clip hold-out (`val`/`test`) trên cả hai profile:
1. `vid1908_img0578_val_01` (`1920x1080`, 300 frames)
2. `vid1908_img0577_test_01` (`3840x2160`, 300 frames)
3. `vid2107_105650_val_01` (`3840x2160`, 300 frames)
4. `vid2107_113031_test_01` (`3840x2160`, 300 frames)

Với **Profile A GPU** (`NVDEC + TensorRT 10.16 FP16`, `detect_stride=1`, xuất Rerun `.rrd` + SQLite WAL + HUD JPEG) và **Profile B CPU** (`OpenCV + OpenVINO 2026.5 IR + Adaptive Stride=3 + MotionGate` @ `1280x720`, xuất SQLite WAL + HUD JPEG).

### 1.2. Các Cổng Nghiệm thu Toàn trình (Assertions)
Với mỗi `(clip, profile)`:
1. Đọc đủ frames không lỗi `CV_INGEST_001` hay exception.
2. Mọi tốc độ hợp lệ thỏa `0 <= speed_kmh <= 160.0` (`implausible_speed_over_160_count == 0`).
3. `FastAPI TestClient` gắn trực tiếp vào cùng `store` và `hub`:
   - `GET /health` -> `200`, `db_mode == "wal"`.
   - `GET /` -> `200` (HTML Live Dashboard).
   - `GET /api/v1/{telemetry,flow,plates,violations}` -> `200`, dữ liệu hợp lệ.
   - `WS /ws/live` -> nhận JSON chứa `frame_jpeg_b64` khác rỗng (`len > 0`) và `telemetry` đúng `camera_id`.
4. Với Profile A GPU: file `.rrd` tồn tại và `size_mb > 0`.
5. Xuất báo cáo chuẩn `eval/results/M6_e2e_verification.json` kèm `git_sha` của commit code sạch, rồi tự động dọn thư mục tạm `runs/m6_e2e/` nếu không truyền `--keep-artifacts`.

---

## 2. Post-Mortem Audit & Bản thiết kế Tách `cv-edge-sdk` (`docs/06-POST-MORTEM-AND-CV-EDGE-SDK-EXTRACTION.md`)

1. **Bảng đối chiếu KPI PRD (`docs/01`) vs Đo đạc thật (`M1–M6`):** Trích dẫn chính xác số đo, file JSON và Git SHA từ `M1..M6` (tuyệt đối không ước lượng hay thêm số giả).
2. **Bài học kỹ thuật & Kiểm soát Rủi ro (`M0–M6`):** Tổng hợp đầy đủ cả thành công lẫn thất bại thực tế (`INT8 PTQ`, `wirqhuy` crop nghiêng, `ultralytics` symlink trap, `H ~ -H`, `predict_only` adaptive stride, Blackwell `sm_120` Myelin FP16+INT8 conflict).
3. **Danh mục Trích xuất `cv-edge-sdk` (Shared Phase):** Phân định rạch ròi:
   - **Shared SDK (`cv-edge-sdk`):** `TensorRunner` (`ONNX/OpenVINO/TRT`), `FFmpegVideoSource` + `OpenCvVideoSource`, `MotionGate`, `StructuredLogger` (JSON + rate-limit + secret scrubbing + `ErrorCode`), `SQLiteEventStore` WAL pattern, `ScaleProportionalKalman` + `C-BIoU` + `AdaptiveStride` (`is_stride_skip`).
   - **Giữ riêng tại `smart-traffic-vn`:** `LprCascade` (`4-corner rectify`, `2-line split`, `VN_OCR_ALPHABET`, `VN Grammar`), `TrafficAnalyticsEngine` (`VN Lane/No-Stop FSM`), `data_centric` active learning pipeline.

---

## 3. Đồng bộ Tài liệu & Exit Gate (`M6`)
1. Cập nhật `README.md` (status badge, bảng tổng hợp kết quả thật M2–M6, hướng dẫn chạy nhanh M1–M6, link specs `M4–M6` & `docs/06`).
2. Cập nhật `STATUS.md` (`M6 -> Done` + Mục `2.11`) và `LESSONS.md`.
3. Chạy sạch `./ops/verify.sh`, `pytest tests/integration/ -v`, `qa_gate --all --require-m2`, `Adversarial Branch Auditor M6`, merge & push `main`.
