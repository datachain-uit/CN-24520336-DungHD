# DDR · Huấn luyện 19 phương pháp trên split chính thức

Đã hoàn tất **57/57 lượt huấn luyện** gồm 19 phương pháp × 3 seed (42, 43, 44). Mỗi phương pháp được huấn luyện lại trên DDR với siêu tham số đã khóa từ APTOS. Không tuning lại trên DDR.

[Notebook 03](../03-ddr-19-methods-full-train.ipynb) · [Nhật ký phiên](session_log.csv) · [Manifest cuối](ddr_19/manifest.json)

## N56 · Các phiên Kaggle

| Phiên | Kế thừa | Run mới | Lũy kế | Trạng thái | Minh chứng |
|---|---:|---:|---:|---|---|
| [P01](https://www.kaggle.com/code/bondyyyyy/03-ddr-19-methods-full-train-p01) | 0 | 15 | 15/57 | RESUME_REQUIRED | [Manifest](sessions/P01/manifest.json) · [Run mới](sessions/P01/new_runs.csv) · [Log](sessions/P01/kaggle.log) |
| [P02](https://www.kaggle.com/code/bondyyyyy/03-ddr-19-methods-full-train-p02) | 15 | 16 | 31/57 | RESUME_REQUIRED | [Manifest](sessions/P02/manifest.json) · [Run mới](sessions/P02/new_runs.csv) · [Log](sessions/P02/kaggle.log) |
| [P03](https://www.kaggle.com/code/bondyyyyy/03-ddr-19-methods-full-train-p03) | 31 | 17 | 48/57 | RESUME_REQUIRED | [Manifest](sessions/P03/manifest.json) · [Run mới](sessions/P03/new_runs.csv) · [Log](sessions/P03/kaggle.log) |
| [P04](https://www.kaggle.com/code/xiayu05/03-ddr-19-methods-full-train-p04) | 48 | 9 | 57/57 | COMPLETED | [Manifest](sessions/P04/manifest.json) · [Run mới](sessions/P04/new_runs.csv) · [Log](sessions/P04/kaggle.log) |

P02–P04 tiếp tục từ phiên liền trước. Số run mới được tính theo hiệu tập mã phương pháp–seed giữa hai phiên liên tiếp. Các bảng từng phiên đã bao gồm run kế thừa. Chỉ dùng bộ P04 để tổng hợp 57 run duy nhất. P01 khởi chạy từ đầu nên để trống `resume_from`.

Trong nhật ký, `started_at` và `finished_at` dùng giờ Việt Nam (UTC+7). Thời lượng worker (`runtime_seconds`) lấy từ hiệu `end − start` của bản ghi FULL_TRAIN cuối trong `history` của mỗi manifest. `kaggle_runtime_seconds` là thời lượng toàn notebook hiển thị trên Kaggle, làm tròn đến giây. Phiên bản Kaggle lần lượt là P01 v5, P02 v38, P03 v2 và P04 v3. `manifest_sha256` được tính trên nội dung byte của tệp tại `manifest_path` trong Git.

## Dữ liệu và giao thức

- Train 6.260 ảnh, validation 2.503 ảnh, test 3.759 ảnh thuộc grade 0–4. Giữ nguyên split chính thức và nhãn gốc.
- Phân tích chính dùng toàn bộ 3.759 ảnh test. Phân tích độ nhạy áp dụng [danh sách loại trừ](../../data_quality/sensitivity_exclude_test.csv) trên dự đoán của 10 ID test, còn 3.749 ảnh. Không thay đổi tập huấn luyện.
- [Commit mã nguồn](https://github.com/datachain-uit/CN-24520336-DungHD/commit/477dea6b32f78663fcd6f17117d926a07cf99383). Ba tệp khóa gồm selection_lock.json, selection_lock_gd2.json và selection_lock_coral_v2.json.

## Kiểm tra và lưu trữ

Log kiểm tra cache trên máy ghi nhận đủ 57/57 run. Script đối chiếu commit, signature, split, label_sha và ba tệp khóa. Với từng run, script kiểm tra SHA-256 của history.json, best.pt, validation.npz và test.npz theo done.json, đồng thời kiểm tra số mẫu, ID, nhãn và xác suất của hai tập dự đoán.

- [run_metrics.csv](ddr_19/run_metrics.csv) lưu số liệu từng phương pháp và seed. [summary.csv](ddr_19/summary.csv) tổng hợp theo phương pháp.
- Mỗi thư mục trong [runs](ddr_19/runs/) lưu done.json, history.json, validation.npz và test.npz. Checkpoint best.pt được giữ trong cache P04 ngoài Git. Khi resume phải dùng output đầy đủ.
- Các số liệu ở đây phục vụ truy vết và mô tả quá trình huấn luyện. Kiểm định H4, bootstrap và hiệu chỉnh Holm được thực hiện riêng.
