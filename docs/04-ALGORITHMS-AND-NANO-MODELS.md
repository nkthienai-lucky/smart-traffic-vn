# 04 — Algorithms & All-Nano Models (`smart-traffic-vn`)

> Tài liệu này quy định ngân sách mô hình **All-Nano (`<= 3M` tham số mỗi stage)** và chi tiết thuật toán lõi giúp hệ thống vừa chạy nhẹ trên Edge (GPU/CPU/NPU), vừa xử lý chính xác bài toán giao thông Việt Nam.

---

## 1. Ngân sách mô hình All-Nano (Model Budget)

Mọi model trên đường nóng (*Edge Online Inference*) phải thỏa mãn ràng buộc **Nano-First** (`<= 3.0M` tham số):

| Stage | Kiến trúc Chính (`Dev/Bench`) | Kiến trúc Thay thế Sạch License | Ngân sách Tham số & Input | Nhiệm vụ & Đầu ra |
|---|---|---|---|---|
| **1. Vehicle Detector** | `YOLO11n` *(`AGPL-3.0`, sau `BaseDetector`)* | `DEIMv2-Nano` / `RT-DETR-Nano` *(`Apache-2.0`)* | `~2.6M` params · `640x640` (hoặc `512x512` trên CPU) | Phát hiện 6 lớp chuẩn (`motorbike`, `car`, `bus`, `truck`, `bicycle`, `person`) |
| **2. 4-Corner LPD** | `YOLO11n-pose` (2 classes `LpD`, `LpV` + 4 keypoints) | `NanoDet / PP-PicoDet` + Light 4-Corner Head *(`Apache-2.0`)* | `~2.9M` params · `320x320` hoặc `416x416` trên crop xe | Phát hiện hộp biển số + **4 đỉnh góc (TL, TR, BR, BL)** + phân biệt 1 dòng / 2 dòng |
| **3. LPR OCR** | `CCT-XS / CCT-S` (`fast-plate-ocr` / Mobile-Conformer) hoặc `CRNN-MobileNetV3-Small` | `PP-OCRv4-mobile-rec` *(`Apache-2.0`)* | `< 2.0M` params · `96x32` hoặc `128x48` sau khi nắn phẳng | Đọc chuỗi ký tự + **phân phối xác suất từng vị trí ký tự** để Temporal Voting |

---

## 2. Perspective-Aware `C-BIoU + NSA Kalman` (Cho góc xiên & 10–15 FPS)

Ở góc camera đường phố xiên:
- Một chiếc xe máy ở đáy ảnh ($y \approx H$, gần camera) có kích thước `80x140 px` và dịch chuyển `40–60 px/frame` ở `10–15 FPS`.
- Một chiếc xe máy giống hệt ở phía trên ảnh ($y \approx 0.25 H$, xa camera) chỉ rộng `20x35 px` và dịch chuyển `6–10 px/frame`.

### Hiệu chỉnh theo phối cảnh
Với mỗi track tại tọa độ chân $(u, y)$, hệ số tỷ lệ phối cảnh chuẩn hóa được xác định từ chiều cao hộp $h$ hoặc tuyến tính theo tọa độ dọc $y$ trong vùng đường:

$$s(y) = \text{clip}\left(\frac{y - y_{\text{horizon}}}{y_{\text{near}} - y_{\text{horizon}}},\; 0.25,\; 1.25\right)$$

1. **Perspective-Aware Buffered IoU (`C-BIoU`):**
   Độ nở đệm (buffer ratio $b$) ở các tầng matching không còn cố định như nhau mọi chỗ mà tỷ lệ theo vận tốc tương đối và độ nhỏ ở vùng xa:
   - Tầng 1 (`unbuffered / small buffer`): $b_1 = 0.15$.
   - Tầng 2 (`perspective motion recovery` khi `10–15 FPS`): mở rộng đệm ngang/dọc theo hướng dự đoán Kalman $b_2(y) = b_{\text{base}} \cdot (0.8 + 0.4 \cdot s(y))$, kết hợp kiểm tra hướng dịch chuyển tối thiểu để không ghép nhầm hai xe máy đi song song.
2. **Noise-Scale Adaptive (`NSA`) Kalman + Hỗ trợ Adaptive Detect Stride:**
   - Giữ cơ chế ma trận nhiễu đo tỷ lệ theo confidence detection $R_k = (1 - c_k) \cdot R_0$ và tỷ lệ kích thước box từ Project 1.
   - Ở chế độ **CPU/NPU (`Adaptive Stride = k`)**, các frame $(t+1 \dots t+k-1)$ không chạy detector vẫn gọi `tracker.predict_only()` (~`0.06 ms`), duy trì hộp vị trí mượt cho giao diện và đếm vạch qua đường mà không tốn chi phí mạng nơ-ron.

---

## 3. Lazy Best-Zone LPR Trigger, 4-Corner Warp & LPR Temporal Voting

### 3.1. Lazy Best-Zone Trigger (Chạy LPD+OCR ít nhất mà trúng nhất)
Thay vì chạy LPD+OCR cho mọi box ở mọi frame, một track $T_i$ chỉ được phép xếp hàng gọi **LPD+OCR** khi thỏa mãn đồng thời:
1. **Lớp hợp lệ:** `class_id` thuộc nhóm có biển số (`motorbike`, `car`, `bus`, `truck`).
2. **Best-Zone Geometry Gate:** Điểm chân xe nằm trong vùng `LPR_ROI` (vùng đủ gần camera) và diện tích bounding box đạt ngưỡng tối thiểu (ví dụ xe máy $\ge 42\times 56\text{ px}$, ô tô $\ge 80\times 60\text{ px}$).
3. **Sharpness & Cooldown:** Phương sai Laplacian của vùng crop đạt ngưỡng chống mờ chuyển động, cách lần gọi trước ít nhất $\Delta f_{\text{cooldown}}$ frame, và số lần gọi tối đa trên mỗi track không vượt `max_lpr_attempts` (ví dụ `7`).
4. **Early-Exit Lock:** Ngừng gọi LPD+OCR ngay lập tức cho $T_i$ nếu **Temporal Voting** đã hội tụ (ví dụ $\ge 3$ frame hợp lệ trùng khớp `VN Regex` với confidence tích lũy $\ge \tau_{\text{lock}}$).

### 3.2. 4-Corner LPD (`LpD` / `LpV`) & Perspective Rectification
Từ dataset `duydieunguyen/licenseplates` (có 4 đỉnh đa giác trên 2 lớp `LpD` và `LpV`):
1. Sắp xếp chuẩn 4 đỉnh góc theo thứ tự bất biến **chiều kim đồng hồ `[Top-Left, Top-Right, Bottom-Right, Bottom-Left]`** trong hệ tọa độ ảnh (`+x` sang phải, `+y` xuống dưới): khử tự cắt bằng kiểm tra tích có hướng cùng dấu dương, xác định cạnh trên (cặp đỉnh thuộc cạnh có `dy` nhỏ và tọa độ trung bình `y` thấp nhất trong vùng roll thực tế `|roll| < 45°`) làm `TL -> TR`, rồi đi tiếp `BR -> BL`. (Các đa giác `> 4` đỉnh được rút gọn qua `convexHull` + tìm epsilon `approxPolyDP` bảo toàn hình thang phối cảnh trước khi fallback `minAreaRect`.)
2. Dùng phép biến đổi phối cảnh `cv2.getPerspectiveTransform` + `cv2.warpPerspective`:
   - Nếu là **`LpD` (1 dòng):** Nắn phẳng trực tiếp về kích thước chuẩn OCR (ví dụ `128x40 px`).
   - Nếu là **`LpV` (2 dòng):** Nắn phẳng về hình chữ nhật chuẩn (ví dụ `96x72 px`), **tách đôi theo dải phân cách ngang tối ưu** (tìm hàng có độ chói/năng lượng biên ngang cực tiểu quanh vùng `0.42..0.58 * H` để tránh cắt rách chữ) rồi ghép ngang `[hàng trên | hàng dưới]` đưa vào cùng một model OCR Nano siêu nhẹ — giúp giảm số model OCR cần nạp xuống còn **1 model duy nhất**.

### 3.3. LPR Temporal Voting & Ngữ pháp Biển số Việt Nam (VN Regex Grammar)
Mỗi lần đọc thành công trên crop thứ $k$ của track $T_i$ cho ra chuỗi $\hat{y}_k$, phân phối xác suất từng vị trí $P_k(c \mid pos)$, lớp biển (`LpD`/`LpV`), cùng trọng số chất lượng ảnh $w_k$ (tổng hợp từ độ tin cậy LPD, độ nét Laplacian, diện tích biển và độ vuông góc):

1. **Lọc & Chuẩn hóa theo ngữ pháp biển số VN (Thông tư 24/2023 & 79/2024):**
   - Biển dân sự phổ biến (sau khi bỏ ký tự phân cách `-`, `.`):
     - Xe máy mới / cũ: `^[0-9]{2}[A-Z][A-Z0-9][0-9]{4,5}$` (ví dụ `59X12345`, `29A123456`, `59AA12345`).
     - Ô tô: `^[0-9]{2}[A-Z][0-9]{4,5}$` (ví dụ `30H12345`, `51K88888`).
     - Biển đặc biệt/kinh doanh (`LD`, `KT`, `CV`, v.v.): bảng regex mở rộng có cấu hình YAML.
2. **Sửa lỗi cặp ký tự hay nhầm theo vị trí (*Position-Aware Confusion Correction*):**
   - Nếu vị trí bắt buộc là **chữ số** (2 ký tự mã tỉnh đầu hoặc 4–5 số cuối): tự động ánh xạ các ký tự hay nhầm nếu xác suất thay thế cao (`O/D/Q -> 0`, `I/L -> 1`, `Z -> 2`, `A -> 4`, `S -> 5`, `G -> 6`, `T -> 7`, `B -> 8`).
   - Nếu vị trí bắt buộc là **chữ cái** (ký tự sê-ri thứ 3): ưu tiên ứng viên chữ cái (`0 -> D/O`, `8 -> B`, `5 -> S`, `4 -> A`, `2 -> Z`).
3. **Bỏ phiếu có trọng số theo thời gian (Weighted Temporal Voting):**
   - Nhóm các ứng viên theo độ dài chuỗi chiếm đa số (có trọng số $w_k$).
   - Tính điểm từng ký tự tại vị trí $j$: $S_j(c) = \sum_{k} w_k \cdot P_k(c \mid j)$.
   - Chọn chuỗi tối ưu khớp VN Regex có tổng điểm lớn nhất, và chỉ công bố `CONFIRMED` khi tổng trọng số tích lũy và tỷ lệ đồng thuận vượt ngưỡng `consensus_min`.

---

## 4. Homography Speed Estimation & Anti-False-Alarm Rules

### 4.1. Đo tốc độ chống nhiễu vùng xa
1. Hiệu chuẩn ma trận Homography $H \in \mathbb{R}^{3\times 3}$ từ $\ge 4$ cặp điểm $(u_i, v_i) \leftrightarrow (X_i, Y_i)\text{ (mét)}$ trên mặt đường thực tế (lưu tại `configs/cameras/<cam_id>.yaml`).
2. Ánh xạ điểm chân xe $p_t = (x_{\text{center}}, y_{\text{bottom}})$ xuống mặt đường: $P_t = \pi(H \cdot [u_t, v_t, 1]^T)$.
3. **Far-Field Uncertainty Guard:** Tính Jacobian cục bộ $\left\|\frac{\partial P}{\partial (u, v)}\right\|$ tại $(u_t, v_t)$ — nếu `1 pixel` tương đương `> max_meters_per_pixel` (ví dụ `> 0.35 m/px`), mẫu đó bị đánh dấu ngoài **Speed Calibration ROI** và không dùng tính vận tốc.
4. **Sliding-Window Median Speed:** Với cửa sổ mẫu $[t - W, t]$ (tối thiểu $\Delta t \ge 0.4\text{s}$ và $\ge 5$ mẫu hợp lệ), lấy vận tốc theo đoạn di chuyển $\Delta s / \Delta t$ (km/h) rồi dùng `median` + lọc ngưỡng vật lý (`0..140 km/h` trong nội đô) để khử giật box.

### 4.2. Đếm lưu lượng & State Machine Vi phạm
- **Đếm hai chiều theo vạch (`Line Crossing`)** dựa trên giao điểm đoạn nối điểm chân $(P_{t-1}, P_t)$ với đường vạch chuẩn (bảo vệ bằng `cooldown` tránh đếm lặp khi xe dừng ngay trên vạch).
- **Anti-False-Alarm FSM (`IDLE -> SUSPECT -> CONFIRMED -> RESOLVED`):**
  - *Đi ngược chiều (`WRONG_WAY`):* Vector chuyển động hợp góc $> 135^\circ$ so với vector làn cho phép trong $\ge N$ frame liên tiếp với quãng đường $\ge d_{\min}$ mét.
  - *Sai làn (`WRONG_LANE`):* Tâm đáy xe nằm liên tục trong polygon làn cấm loại xe đó trong $\ge \Delta t_{\text{lane}}$ giây.
  - *Dừng/đỗ trái phép (`ILLEGAL_STOP`):* Vận tốc Homography `< 2 km/h` liên tục trong vùng cấm dừng quá `dwell_threshold_sec`.

---

## 5. Data-Centric Active Learning Scoring

Ở vòng lặp ngoại tuyến trên `VID_2107` / `VID_1908`, hệ thống tự động chấm điểm độ "khó" của từng khung hình/clip chưa có nhãn để chọn ra **Top-$K$ mẫu giá trị nhất** đưa vào fine-tune:

$$\text{Score}(f) = \alpha \cdot \text{LowConfCount}(f) + \beta \cdot \text{TrackBreakCount}(f) + \gamma \cdot \text{LprDisagreementCount}(f)$$

Trong đó:
- `LowConfCount`: Số detection nằm trong vùng bất định ($0.25 \le c \le 0.55$) hoặc bị phân mảnh giữa `motorbike` và `bicycle/person`.
- `TrackBreakCount`: Số track đột ngột mất dấu giữa lòng đường (không nằm ở biên ảnh).
- `LprDisagreementCount`: Số track đi qua Best-Zone nhưng các frame OCR ra ký tự mâu thuẫn nhau hoặc không khớp VN Regex.
