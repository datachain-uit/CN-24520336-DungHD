# DDR · N51 | Kiểm toán DR grading

**Đã duyệt 69/69 cặp.** Phân tích chính giữ 3.759 ảnh Test. Phân tích độ nhạy dùng 3.749 ảnh sau khi lọc dự đoán theo 10 ID Test. Giữ nguyên split và nhãn gốc.

## Dữ liệu và phạm vi

[Nguồn DDR](https://github.com/nkicsl/DDR-dataset) · [Li et al., 2019, Bảng 3](https://doi.org/10.1016/j.ins.2019.06.011) · [Bản Kaggle](https://www.kaggle.com/datasets/bondyyyyy/dataset-ddr)

| Split | Tổng | Grade 5 | Grade 0–4 |
|---|---:|---:|---:|
| Train | 6835 | 575 | 6260 |
| Valid | 2733 | 230 | 2503 |
| Test | 4105 | 346 | 3759 |
| Tổng | 13673 | 1151 | 12522 |

Giữ nguyên CHECK_INPUT của lần chạy 01. Mốc Train dự kiến 6320 cao hơn số đếm 60 ảnh. Số thực tế 6835 − 575 = 6260 khớp Bảng 3. Kiểm tra hash đối chiếu với bản đã kiểm kê.

## Minh chứng trong audit/

- Notebook 01 cung cấp grades.csv, checks.csv, prior.csv và exact_summary.csv. Có 97 nhóm trùng tuyệt đối gồm 197 ảnh, 104 cặp, 9 nhóm xuyên tập, không có nhóm mâu thuẫn nhãn. Không có cặp trùng tuyệt đối Train–Test trực tiếp.
- Notebook 02 cung cấp exact_pairs.csv, thresholds.csv và summary.json. Các số liệu là bản ghi tại thời điểm sàng lọc. Trong 33386 cặp đã chấm điểm, 69 cặp khác hash đạt tiêu chí ưu tiên (usable, pHash ≤ 6, dHash ≤ 6, SSIM ≥ 0.94, NCC ≥ 0.97, IoU ≥ 0.90). Còn 8847177 ứng viên chưa chấm điểm. Không suy rộng thành kiểm tra trực quan toàn bộ dữ liệu.

## Đánh giá trực quan và phân tích độ nhạy

Ghép [danh sách ứng viên](data_quality/review_69.csv) và [phiếu duyệt](data_quality/manual_review.csv) theo mã `case`. Có 64 cặp mà cả hai ảnh đều thuộc Grade 0–4 và 5 cặp có ảnh Grade 5. Trường pending trong [summary.json](audit/summary.json) phản ánh thời điểm sàng lọc trước khi duyệt.

| Quyết định thủ công | Tổng số cặp | Train–Test |
|---|---:|---:|
| SAME | 63 | 10 |
| RELATED | 5 | 0 |
| DIFFERENT | 1 | 1 |
| Tổng | 69 | 11 |

SAME biểu thị nhận định hai phiên bản có cùng ảnh gốc. RELATED được dùng khi nghi ngờ hai lần chụp có liên quan. DIFFERENT biểu thị hai ảnh khác nhau. Các quyết định này không xác nhận danh tính bệnh nhân.

Năm cặp DDR-29, DDR-57, DDR-63, DDR-68 và DDR-69 giữ quyết định RELATED của người duyệt. Ghi chú chỉ đề cập chênh lệch độ sáng. Cần xem lại dấu hiệu của hai lần chụp riêng biệt trước khi diễn giải. Không cặp nào trong năm cặp này thuộc Train–Test.

### Cách áp dụng danh sách loại

1. Chọn các cặp `split=test-train` và `manual_decision=SAME`. DDR-08 là DIFFERENT nên được giữ lại. [Danh sách đã lưu](data_quality/sensitivity_exclude_test.csv) có 10 giá trị `id_i` riêng biệt thuộc Test. `id_j` là ảnh Train tương ứng.
2. Kiểm tra đủ 3.759 ID Test trước khi lọc và đủ 10 ID khớp danh sách. Tính chỉ số chính trên toàn bộ Test, sau đó tính lại trên 3.749 ID còn lại cho mọi phương pháp và seed. Không thay đổi dữ liệu huấn luyện.
3. Đối chiếu QWK, Macro-F1 và độ ổn định của kết luận. Danh sách được commit tại `fa2787d` khi FULL_TRAIN đã bắt đầu. Đây là phân tích độ nhạy với các cặp phát hiện được. Tính độc lập theo bệnh nhân chưa được xác minh.

## Huấn luyện và truy vết

[Notebook 03](baselines/03-ddr-19-methods-full-train.ipynb) dùng cấu hình đã khóa từ APTOS. Chạy đủ 19 phương pháp cho seed 42 trước khi chuyển sang 43, rồi 44. Đã hoàn thành [57/57 lượt trên split chính thức](baselines/FULL_TRAIN/README.md).

- [CPU_TEST](baselines/CPU_TEST/cpu_tests.json) đạt với 19 hàm mất mát, 3 kiểu đầu ra và 3 tệp khóa.
- [GPU_PREFLIGHT](baselines/GPU_PREFLIGHT/preflight.json) đạt trên hai Tesla T4. A8 và CORAL v2 chạy một epoch mỗi phương pháp mất 219,04 giây tuần tự và 117,04 giây song song, tăng tốc 1,8715 lần.
- [Manifest preflight](baselines/GPU_PREFLIGHT/manifest.json) ghi [commit mã nguồn 477dea6](https://github.com/datachain-uit/CN-24520336-DungHD/commit/477dea6b32f78663fcd6f17117d926a07cf99383). Kết quả preflight chỉ phục vụ kiểm thử kỹ thuật. [Nhật ký P01–P04](baselines/FULL_TRAIN/session_log.csv) ghi số lượt mới, số lượt lũy kế và SHA-256 của từng manifest.
