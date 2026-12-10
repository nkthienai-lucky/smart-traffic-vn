# ADR-003: Quy trình Data-Centric Active Learning & VN Traffic Proxy Metrics

- **Trạng thái:** Accepted (`2026-12-10`)
- **Phạm vi:** Quản trị dữ liệu (`VID_2107`, `VID_1908`, Kaggle) và đánh giá chất lượng mô hình.

## Bối cảnh
Kho video thực tế trên Google Drive (`VID_2107` `14.3 GB` & `VID_1908` `14.5 GB`) phản ánh đúng mật độ xe máy, ánh sáng và góc quay đường phố Việt Nam nhưng **không có file nhãn Ground Truth sẵn**. Trong khi đó, việc tự gắn nhãn thủ công toàn bộ hàng trăm nghìn frame là bất khả thi, còn việc cắt ngẫu nhiên các frame gần nhau vào cả `train` và `val` sẽ gây **frame leakage** nghiêm trọng làm sai lệch kết quả.

## Quyết định
1. **Loại trừ các bộ dataset phương tiện Kaggle kém chất lượng:**
   Không trộn các dataset xe cộ Kaggle bên thứ 3 (nhãn lệch chuẩn, độ phân giải thấp, sai taxonomy) vào vòng huấn luyện. Nguồn dữ liệu phương tiện duy nhất cho domain Việt Nam là kho video thực địa **`VID_2107` & `VID_1908`** kết hợp **Offline Teacher-Student Pseudo-Labeling + Spot-Check QA**.
2. **Session-Boundary Split (Cấm trộn frame cùng session):**
   Tải chọn lọc theo clip/file từ `VID_2107` và `VID_1908`; phân chia cứng `train / val / hold-out test` theo **tệp video hoặc mốc thời gian tách biệt**, có bước kiểm tra tự động `CV_DATA_001` và khử trùng lặp ảnh `pHash` trước khi train.
3. **Active Learning tập trung vào Ca Khó (*Hard-Case Mining*):**
   Dùng mô hình Nano hiện tại chạy qua tập `unlabeled train clips`, chỉ trích xuất Top-$K$ khung hình có điểm khó cao (*độ tin cậy vùng bất định, đứt track đột ngột giữa đường, bất đồng OCR nhiều frame*) để Teacher ngoại tuyến sinh nhãn và con người/script kiểm duyệt sạch.
4. **Dual Evaluation Protocol (GT Benchmarks + VN Proxy Metrics):**
   - Song song với benchmark có GT (`Kaggle LPD 30%`, `Kaggle LPR`, `VN Val` tự gắn nhãn sạch, `VisDrone 10–15 FPS`), chạy bắt buộc `eval/proxy_metrics.py` trên video Hold-Out thực tế để đo **Track Fragmentation Rate**, **Short-Track Ghost Ratio**, **VN-Regex Valid Rate**, **LPR Flip Rate**, và **Speed Plausibility**.

## Hệ quả
- **Tích cực:** Tránh được ảo giác chỉ số do rò rỉ dữ liệu, tiết kiệm 80–90% công sức chuẩn bị dữ liệu mà vẫn nhắm trúng điểm yếu của model Nano trên giao thông VN.
- **Đánh đổi:** Cần kỷ luật cao ở khâu tổ chức manifest dataset (`configs/datasets/registry.yaml`) và kiểm tra QA tự động trước mỗi vòng fine-tune.
