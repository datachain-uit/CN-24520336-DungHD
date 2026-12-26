# DDR · N51 | Kiểm toán DR grading

**Đang chờ duyệt trực quan.** File sensitivity_exclude_test.csv chỉ có tiêu đề, chưa được dùng tính kết quả. Không thay đổi split, nhãn hay ảnh gốc.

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

## Duyệt trong data_quality/

1. Xem 23 trang của notebook 02B theo mã DDR-01 đến DDR-69. Ưu tiên 11 cặp Test–Train đầu tiên. Xem ảnh trước khi tra nhãn và điểm trong review_69.csv. Giữ nguyên bảng ứng viên này.
2. Điền manual_review.csv theo case, mỗi dòng một cặp. manual_decision nhận SAME (cùng ảnh gốc dù đã cắt, nén hoặc đổi sáng), RELATED (có liên quan nhưng là ảnh chụp khác), DIFFERENT (hai ảnh khác nhau), ? (chưa rõ). Để trống nếu chưa xem. Ghi căn cứ vào notes, ví dụ các nhánh mạch tương ứng hoặc khác nhau. Không suy ra danh tính bệnh nhân từ độ giống.
3. Ô cuối 02B dùng DECISIONS và NOTES theo số thứ tự 1–69. Nếu nhập bằng CSV, đọc CSV vào hai biến này trước khi chạy phần xuất thay cho hai dòng khởi tạo rỗng. Đối chiếu reviewed_69.csv với phiếu đã điền.
4. Chỉ sau khi 11 cặp Test–Train có kết luận dứt điểm, thay file tạm bằng sensitivity_exclude_test.csv do 02B xuất và cập nhật trạng thái ở đầu README. Chỉ giữ cặp SAME trong nhóm này. id_i là ảnh Test, id_j là ảnh Train. Số ảnh Test phân tích độ nhạy bằng 3759 trừ số id_i duy nhất trong file đã duyệt. Áp dụng cùng danh sách cho mọi phương pháp và seed. Phân tích chính vẫn dùng 3759 ảnh.
5. Hoàn tất các cặp còn lại để lưu hồ sơ. Trong 69 cặp có 64 cặp cả hai ảnh thuộc Grade 0–4 và 5 cặp có Grade 5. Các cặp Train–Valid và trong cùng tập được ghi nhận riêng, không đưa vào danh sách loại Test này.
