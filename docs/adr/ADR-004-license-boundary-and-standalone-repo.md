# ADR-004: Ranh giới bản quyền, Standalone Polyrepo & Chiến lược tách `cv-edge-sdk`

- **Trạng thái:** Accepted (`2026-12-10`)
- **Phạm vi:** Tổ chức repository, bản quyền mã nguồn/dữ liệu và tái sử dụng mã nguồn giữa Project 1 & Project 2.

## Bối cảnh
Dự án kết hợp nhiều thành phần có giấy phép khác nhau:
- Detector phát triển nhanh (`YOLO11n`, `YOLO11n-pose`) thuộc hệ sinh thái **`AGPL-3.0`**.
- Dataset `duydieunguyen/licenseplates` ghi giấy phép **`Unknown`** trên Kaggle, trong khi `wirqhuy/vietnamese-license-plate-ocr` có giấy phép **`MIT`**.
- Project 1 (`edge-mtmc-tracker`) và Project 2 (`smart-traffic-vn`) dùng chung một số module hạ tầng lõi (`BaseDetector`, `C-BIoU + NSA Kalman`, `cv_logging`).

## Quyết định
1. **Giữ `smart-traffic-vn` là một Standalone Repository độc lập (Option B):**
   Nằm ngang hàng với `edge-mtmc-tracker` trong `AI-Engineer-CV/`, dùng `MediaMTX` làm Media Plane nếu cần phát RTSP, tuyệt đối không gộp thành một Monolith VMS.
2. **Tường lửa bản quyền (`License Boundary`):**
   - Mã nguồn ứng dụng (`tracking/`, `lpr/`, `analytics/`, `runtime/`, `api/`) được viết sạch với chuẩn `MIT`/`Apache-2.0`, giao tiếp với detector thông qua giao diện `BaseDetector` + runtime xuất file **`ONNX / TensorRT / OpenVINO`**. Khi cần thương mại hóa không dính `AGPL-3.0`, chỉ cần thay weight `YOLO11n` bằng `DEIMv2-Nano` / `RT-DETR-Nano` (`Apache-2.0`) cùng giao diện.
   - Mọi dataset có license `Unknown` (như `duydieunguyen/licenseplates`) được gắn thẻ **`research/benchmark-only`** trong `registry.yaml`; tách biệt rõ ràng weights huấn luyện trên nguồn `MIT/Apache-2.0` khi đóng gói thương mại.
3. **Rule of Two cho `cv-edge-sdk`:**
   Chỉ sau khi hoàn thành `smart-traffic-vn` (`M6`), mới trích xuất phần code thực sự dùng chung ở cả Project 1 và Project 2 (`BaseDetector`, `C-BIoU + NSA Kalman`, `cv_logging`, `MotionGate`) thành thư viện Python nhẹ **`cv-edge-sdk`** (Shared Phase).

## Hệ quả
- **Tích cực:** Đảm bảo tốc độ nghiên cứu & benchmark nhanh ở M1–M3 với `YOLO11n` nhưng vẫn an toàn tuyệt đối về mặt kiến trúc và bản quyền khi chuyển giao sản phẩm.
- **Đánh đổi:** Có một phần code hạ tầng nhỏ (`logging_utils`, `BaseDetector`, `C-BIoU`) tạm sao chép/cải tiến tại chỗ ở Project 2 trước khi hợp nhất vào `cv-edge-sdk` ở Shared Phase.
