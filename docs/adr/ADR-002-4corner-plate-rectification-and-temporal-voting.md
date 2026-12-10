# ADR-002: 4-Corner Plate Rectification (`LpD`/`LpV`) & LPR Temporal Voting

- **Trạng thái:** Accepted (`2026-12-10`)
- **Phạm vi:** Mô-đun nhận diện và đọc biển số Việt Nam (`src/traffic_vn/lpr/`).

## Bối cảnh
Biển số xe tại Việt Nam có cả **1 dòng (`LpD`)** và **2 dòng (`LpV`)**, thường xuất hiện ở góc camera xiên nghiêng `20°–45°`, kích thước nhỏ và dễ nhòe chuyển động. Nếu chỉ dùng Detector trả về hộp chữ nhật trục ngang-dọc (*axis-aligned bounding box*) rồi đưa thẳng vào OCR 1 dòng:
- Góc nghiêng làm sai lệch hình dạng ký tự (`0` thành `D`, `4` thành `A`).
- Biển 2 dòng bị ép dọc khiến các ký tự hai hàng chồng chéo nhau.
- Đọc đơn khung hình (single-frame OCR) cho độ tin cậy thấp và dễ đổi biển số liên tục giữa các frame.

## Quyết định
1. **Dùng 4-Corner Nano LPD (`duydieunguyen/licenseplates`):**
   Huấn luyện mô hình Nano dự đoán đồng thời loại biển (`LpD` / `LpV`) và **4 điểm góc đa giác (`TL, TR, BR, BL`)** thay vì chỉ box 4 số.
2. **Perspective Warp + Tách ghép 2 dòng cho `LpV`:**
   - Nắn phẳng vùng biển số bằng `getPerspectiveTransform` từ 4 đỉnh vừa dự đoán.
   - Với `LpV` (2 dòng): tìm rãnh ngang năng lượng tối thiểu quanh vùng giữa để tách trên/dưới và ghép ngang thành dải 1 dòng duy nhất trước khi đưa vào **1 model OCR Nano chung** (`CCT-XS` / `CRNN-Nano`).
3. **Quality-Weighted Temporal Voting + VN Plate Regex:**
   - Gộp phân phối xác suất từng vị trí ký tự từ các khung hình chất lượng cao của cùng 1 `track_id`.
   - Áp dụng **Position-Aware Confusion Correction** (`0/O/D`, `8/B`, `5/S`, `2/Z`, `1/I/L`, `4/A`) theo luật định dạng biển số Việt Nam (Thông tư `24/2023` & `79/2024`).

## Hệ quả
- **Tích cực:** Đạt độ chính xác đọc biển thực tế vượt trội trên video góc xiên chỉ bằng 1 model OCR Nano siêu nhẹ; kết quả đầu ra ổn định theo từng hành trình xe.
- **Đánh đổi:** Cần bước chuẩn hóa nhãn polygon sang 4 keypoints có thứ tự bất biến `(TL, TR, BR, BL)` trong pipeline dữ liệu tại `M1–M3`.
