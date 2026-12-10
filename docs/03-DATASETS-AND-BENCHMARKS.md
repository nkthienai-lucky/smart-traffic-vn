# 03 — Datasets, Ingestion Strategy & Benchmarks (`smart-traffic-vn`)

> Tài liệu này kiểm kê toàn bộ nguồn dữ liệu thực tế đã được xác minh cho `smart-traffic-vn`, thiết lập quy trình tải/crawl an toàn không rò rỉ dữ liệu, và định nghĩa bộ tiêu chí đánh giá (cả **Ground-Truth Benchmark** lẫn **VN Traffic Proxy Metrics**).

---

## 1. Kho video giao thông Việt Nam thực tế (Google Drive)

Hai thư mục Google Drive được người dùng cung cấp đã được kiểm kê trực tiếp bằng CLI `gdrive` vào ngày `2026-12-10` (tổng cộng **7 file video, ~28.8 GB**):

### 1.1. Thư mục `VID_2107` — Folder ID: `1XxIQckKnaxcQdNUlHv9-rkbWO4J6BZ9m`

| STT | File Name | Drive File ID | Format | Kích thước | Vai trò dự kiến (M1–M6) |
|---|---|---|---|---|---|
| 1 | `20260721_101121.mp4` | `11UeperGg_pCvCkgHJ7CmmZPHFuPhRG_1` | `video/mp4` | `5.7 GB` | Trích clip train/hard-mining (theo đoạn thời gian tách biệt) |
| 2 | `20260721_105650.mp4` | `16BtPWL1yyHOarBQHVlC45ZpHohspRkBr` | `video/mp4` | `4.3 GB` | Trích clip validation (session riêng biệt sau 10:56) |
| 3 | `20260721_113031.mp4` | `19dVOlnM467GKY_Bxqk7ibvP5rpT9lgri` | `video/mp4` | `4.3 GB` | Hold-out test / Proxy benchmark & Live Demo (`11:30`) |

### 1.2. Thư mục `VID_1908` — Folder ID: `1XUkgvEYWAj1IF3E6KHsvA9007_v01Ihc`

| STT | File Name | Drive File ID | Format | Kích thước | Vai trò dự kiến (M1–M6) |
|---|---|---|---|---|---|
| 1 | `20260819_100801.mp4` | `105t7IngDWMu7ad7hb7O7KNfIb-GzLgEn` | `video/mp4` | `5.8 GB` | Fine-tune / Active Learning đa điều kiện ánh sáng ngày `19/08` |
| 2 | `20260819_104500.mp4` | `1bSNWGcxMXcYUs-Dk7fjF8dS7XAtceoIB` | `video/mp4` | `5.6 GB` | Hold-out Proxy benchmark buổi sáng muộn `19/08` |
| 3 | `4K_3.840 x 2.160_IMG_0577.MOV` | `1OIb0qAHkmfACCBMKjmvkV_FYS0Tg_rhl` | `video/quicktime` | `2.0 GB` | Kiểm chứng **4K small-plate / far-field LPR & Homography** |
| 4 | `HD_1.920 x 1.080_IMG_0578.MOV` | `1TW7ZnmMuHx2syMIKGz9DUy_tfuKW4Gn9` | `video/quicktime` | `1.1 GB` | **M1 Smoke Target đầu tiên** (nhẹ nhất `1.1 GB`, đủ 1080p để chạy ngay baseline & profiler) |

### 1.3. Chính sách tải chọn lọc & Chống rò rỉ theo Session (`Session-Boundary Split`)
- **Không kéo bừa cả `28.8 GB` ở M1:** Bắt đầu với `HD_1.920 x 1.080_IMG_0578.MOV` (`1.1 GB`) và `4K_3.840 x 2.160_IMG_0577.MOV` (`2.0 GB`) để xác minh FPS, codec, góc quay, độ phân giải biển số và độ khó xe máy. Với các file `4.3–5.8 GB`, tải theo lịch trình M2 và cắt thành các clip `60–180 giây` phục vụ active learning.
- **Zero Frame/Session Leakage:**
  - Tuyệt đối **cấm** trộn frame từ cùng một clip vào cả `train` và `val/test`.
  - Bắt buộc chia tập theo **File ID / khoảng thời gian tách biệt tối thiểu 10 phút** (ví dụ: `VID_2107` 10:11 dùng để train/mine, 10:56 dùng để validation, 11:30 và `VID_1908` 10:45 giữ làm **Unseen Test Set**).

---

## 2. Dataset Kaggle cho LPD, LPR & Phương tiện VN

### 2.1. Dataset đã chỉ định & xác minh metadata trên Kaggle API

| Thành phần | Dataset Slug | Dung lượng | Quy mô & Nhãn | License ghi trên Kaggle | Ghi chú kỹ thuật & Xử lý |
|---|---|---|---|---|---|
| **LPD (4-Corner Polygon)** | [`duydieunguyen/licenseplates`](https://www.kaggle.com/datasets/duydieunguyen/licenseplates) | `1,008.3 MB` (`~1.01 GB`) | `~5,000` ảnh, gồm `LpD` (1 dòng `~3,510` mẫu) & `LpV` (2 dòng `~1,625` mẫu); nhãn Polygon 4 điểm góc; chia 70/30 | `Unknown` *(Gắn cờ `research/benchmark-only`)* | Chuyển đổi nhãn Polygon sang chuẩn **`4 keypoints (TL, TR, BR, BL)` + bounding box** cho `YOLO11n-pose` để học đồng thời 2 lớp `LpD`/`LpV` và 4 góc nắn phẳng |
| **LPR (VN OCR)** | [`wirqhuy/vietnamese-license-plate-ocr`](https://www.kaggle.com/datasets/wirqhuy/vietnamese-license-plate-ocr) | `10.97 MB` | Ảnh crop biển số VN gắn nhãn chuỗi ký tự OCR | **`MIT`** *(Sạch thương mại)* | QA lại toàn bộ nhãn (chuẩn hóa bỏ dấu `-`/`.` tùy cấu hình train, tách 1 dòng vs 2 dòng, kiểm tra ký tự lỗi chính tả bằng VN Regex) |

### 2.2. Chính sách loại trừ dataset phương tiện Kaggle kém chất lượng & Chiến lược Domain Xe máy VN (`VID_2107` / `VID_1908`)
- **Chính sách khóa nguồn dữ liệu (Đã rà soát tại M0):** Các bộ dữ liệu phương tiện giao thông VN công khai trên Kaggle (như các bộ gắn nhãn cộng đồng không đồng nhất góc máy, sai hộp, thiếu lớp hoặc độ phân giải thấp) **bị loại trừ hoàn toàn** khỏi pipeline huấn luyện vì không đủ chất lượng và gây nhiễu domain.
- **Nguồn domain phương tiện VN duy nhất:** Sử dụng trực tiếp kho video thực địa **`VID_2107` (`14.3 GB`)** và **`VID_1908` (`14.5 GB`)** kết hợp quy trình **Offline Teacher-Student Distillation & Data-Centric Active Learning** ở **M2**:
  1. Dùng Teacher detector độ chính xác cao chạy **ngoại tuyến** (không đưa lên đường nóng Edge) sinh nhãn khởi tạo trên tập clip `train` đã tách session.
  2. Dùng **Hard-Case Miner** lọc ra các khung hình có mật độ xe máy dày, che khuất hoặc tracker bị đứt để **Human/Script Spot-Check QA** làm sạch nhãn.
  3. Huấn luyện/chưng cất xuống **Nano Vehicle Detector (`<= 3M` params)** và kiểm chứng trên tập VN Val giữ kín (độc lập session) + `VisDrone2019-MOT`.
- **Local Anchor Dataset:** Tận dụng sẵn **`VisDrone2019-MOT`** từ Project 1 (`/home/ad1/Code/AI-Engineer-CV/edge-mtmc-tracker/data/prepared/visdrone_mot`) làm chuẩn đánh giá tracker `TrackEval` góc cao nhiều xe máy/ô tô.
- **Canonical Class Taxonomy (6 lớp chuẩn toàn dự án):**
  Mọi nguồn nhãn xe (COCO baseline, VisDrone benchmark, pseudo-labels trên `VID_*`) đều ánh xạ về 6 lớp thống nhất trong `src/traffic_vn/data_centric/taxonomy.py`:
  `0: motorbike` · `1: car` · `2: bus` · `3: truck` · `4: bicycle` · `5: person`
- **Dataset QA Gate (Tự động ở M1):**
  - Kiểm tra ảnh hỏng, ảnh trùng lặp bằng **perceptual hash (`pHash` / `dHash`)** chống trùng lặp chéo giữa các split `train`/`val`/`test`.
  - Kiểm tra bounding box ngoài biên (`[0, 1]`), box diện tích quá nhỏ (`< 8x8 px`), và polygon LPD không đủ hoặc sai thứ tự 4 đỉnh.
  - Bắt buộc ghi nguồn gốc và license vào `configs/datasets/registry.yaml`.

---

## 3. Giao thức Đánh giá: Ground-Truth Benchmarks + VN Proxy Metrics

### 3.1. Nhánh Ground-Truth Benchmark (Có nhãn chuẩn)
1. **Vehicle Detector Nano:** `mAP50`, `mAP50-95`, riêng `mAP50(motorbike)` và `Precision/Recall` ở kích thước vật thể nhỏ/trung bình trên VN Val Set (tách session) + `VisDrone2019-MOT-val`.
2. **Perspective-Aware Tracker:** Chạy `TrackEval` (`HOTA`, `IDF1`, `MOTA`, `IDSW`) trên `VisDrone2019-MOT-val` được **downsample xuống 10 FPS và 15 FPS** (mô phỏng camera giao thông tụt FPS).
3. **4-Corner LPD Nano:** `Box mAP50`, `mAP50-95` tách riêng `LpD` & `LpV`, kèm **4-Corner Localization Error** (sai số L1 chuẩn hóa trên cạnh biển số) trên tập test 30% của `duydieunguyen/licenseplates`.
4. **LPR Nano OCR:** `Character Error Rate (CER)` và `Exact Sequence Match Rate` trên `wirqhuy/vietnamese-license-plate-ocr` (có tách đánh giá `LpD` vs `LpV` nếu có metadata).

### 3.2. Nhánh VN Traffic Proxy Metrics (Trên video thực tế `VID_2107`/`VID_1908` chưa có full GT)
Theo Nguyên tắc #4 của `AI-Engineer-CV-Roadmap/ROADMAP.md`, trên video đường phố Việt Nam không có GT đầy đủ, hệ thống đo **5 chỉ số Proxy khách quan** (tất cả được tính tự động bởi `eval/proxy_metrics.py`):

| Chỉ số Proxy | Định nghĩa | Ý nghĩa chất lượng |
|---|---|---|
| **1. Track Fragmentation Rate** | Số track mới phát sinh bất thường bên trong vùng ROI giữa đường (không phải biên vào/ra) trên 1.000 frame | Giảm mạnh khi Vehicle Detector ổn định hơn & Tracker ít đứt gãy hơn |
| **2. Short-Track Ghost Ratio** | Tỷ lệ track tồn tại `< 5` frame hoặc không dịch chuyển khỏi hộp nhiễu | Phát hiện hiện tượng detect chập chờn / false positive nền đường |
| **3. VN-Plate Regex Valid Rate** | Tỷ lệ track xe đi qua vùng Best-Zone có kết quả biển số khớp định dạng hợp lệ của Thông tư `24/2023` & `79/2024` (ví dụ `59A-123.45`, `29A1-234.56`) | Đo trực tiếp chất lượng phối hợp LPD + Warp + OCR + Temporal Voting trên video thật |
| **4. LPR Consensus Stability (Flip Rate)** | Tỷ lệ số track bị đổi chuỗi ký tự dự đoán sau khi đã khóa hoặc độ phân kỳ OCR giữa các frame của cùng 1 track | Chứng minh hiệu quả của **Temporal Voting** so với Single-Frame |
| **5. Speed Plausibility & Rejection Rate** | Phân phối tốc độ đo được (p50/p95 `km/h`) và tỷ lệ mẫu bị bộ lọc vùng xa loại bỏ | Đảm bảo không phát sinh tốc độ phi vật lý (`< 0` hoặc `> 160 km/h` trong đô thị) |

*(Kèm **Human Spot-Check Set** `100–200` tracks ngẫu nhiên từ Unseen Hold-out clips để kiểm chứng chéo với Proxy Metrics ở M2–M4.)*
