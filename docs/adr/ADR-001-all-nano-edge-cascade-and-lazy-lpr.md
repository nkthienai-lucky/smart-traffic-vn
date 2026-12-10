# ADR-001: Ràng buộc All-Nano Edge Cascade & Lazy Best-Zone LPR Trigger

- **Trạng thái:** Accepted (`2026-12-10`)
- **Phạm vi:** Kiến trúc mô hình suy luận đường nóng (*Edge Online Pipeline*) của `smart-traffic-vn`.

## Bối cảnh
Hệ thống phân tích giao thông đường phố Việt Nam cần chạy thực tế trên phần cứng Edge nhỏ gọn (`RTX 5060 8 GiB` / `Jetson` / `Edge CPU` / `NPU`). Nếu dùng mô hình kích thước trung/lớn (`YOLOv8m/l`, `Transformer` nặng) hoặc chạy phát hiện biển số + OCR ở mọi khung hình cho toàn bộ xe máy trên đường phố đông đúc, tài nguyên GPU/CPU sẽ bị bão hòa ngay lập tức (`VRAM` tăng cao, CPU tụt về `< 1 FPS`).

## Quyết định
1. **Ràng buộc All-Nano (`<= 3.0M` tham số/stage):**
   Toàn bộ 3 mô hình trên đường nóng (**Vehicle Detector**, **4-Corner LPD**, **LPR OCR**) bắt buộc dùng kiến trúc **Nano** (`<= 3M` params, ONNX `< 10 MB`). Bất kỳ model lớn nào (`Large`/`XLarge`) chỉ được phép chạy ngoại tuyến trong công cụ *Semi-Auto Labeling Teacher*.
2. **Tầng Cascade theo sự kiện (Lazy Best-Zone LPR Trigger):**
   Vehicle Detector -> Perspective Tracker (`C-BIoU + NSA Kalman`) chạy chính; mô-đun **LPD + OCR** chỉ được kích hoạt cho từng `track_id` khi xe đi vào vùng `Best-Zone`, đạt độ nét Laplacian tối thiểu, qua thời gian `cooldown` và **ngừng gọi ngay lập tức (Early-Exit)** khi Temporal Voting đã chốt biển số hợp lệ.
3. **Hai Profile thực thi (`Profile A GPU` vs `Profile B CPU/NPU`):**
   - `Profile A (GPU)`: `FFmpeg NVDEC` + `TensorRT 10.16 FP16` (`INT8` bắt buộc qua Precision Gate `CV_MODEL_004`).
   - `Profile B (CPU/NPU)`: `ONNX Runtime` / `OpenVINO` + **Adaptive Detect Stride (`5–10 FPS`)** + **Motion Gate**, trong đó Tracker siêu nhẹ (`< 0.1 ms`) chạy nội suy đủ mọi khung hình.

## Hệ quả
- **Tích cực:** Giữ độ trễ cực thấp, cắt giảm `>= 75%` số lần gọi LPD/OCR, có khả năng chạy thật trên CPU/NPU mà không sụt FPS về mức không sử dụng được.
- **Đánh đổi:** Mô hình Nano có dung lượng biểu diễn nhỏ hơn trên cảnh cực nhỏ/tối, vì vậy bắt buộc phải đi kèm vòng lặp **Data-Centric Fine-Tuning** (xem [ADR-003](./ADR-003-data-centric-active-learning-and-proxy-metrics.md)).
