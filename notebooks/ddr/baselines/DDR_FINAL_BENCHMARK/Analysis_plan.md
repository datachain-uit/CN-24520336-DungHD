# N55 · Kế hoạch phân tích H4 trên DDR

Ngày soạn 01/01/2027 · Review 27/12 mục 6.2 và Review 31/12, QĐ51. Bản kế hoạch có hiệu lực từ commit đưa tệp này vào repo. Ghi SHA commit vào Chương 7 và ghi lý do mọi sửa đổi sau đó vào nhật ký.

## Câu hỏi và thời điểm chốt

Trong 21 khác biệt robust của APTOS, bao nhiêu khác biệt lặp lại trên DDR và bao nhiêu đảo chiều với đủ bằng chứng? Đây là kế hoạch sau huấn luyện. Khi soạn, 57/57 run đã hoàn tất, bảng test đã được sinh và một dòng A0 seed 42 đã xuất hiện khi kiểm tra cấu trúc CSV. Không tuyên bố đăng ký trước khi dữ liệu có sẵn. Chỉ bắt đầu so sánh các phương pháp DDR sau commit kế hoạch. Ghi nhận riêng nếu người phân tích đã xem các so sánh trước đó.

## Dữ liệu cố định

- Mốc dữ liệu Git 4c2d9f44d95634f6a3ee19091912bc572374e749. Dùng [APTOS FINAL V2](../../../aptos/baselines/APTOS_FINAL_BENCHMARK_NEW/APTOS_FINAL_BENCHMARK_V2/robust_conclusions.csv), subset all. Đối chiếu đúng 108 khóa (method, reference, metric), trong đó 6 robust_better và 15 robust_worse. Dừng nếu không khớp bảng dưới.
- DDR dùng [P04](../FULL_TRAIN/ddr_19/manifest.json), 19 phương pháp × seed 42, 43, 44. Mỗi run sử dụng ids, y, pred và xác suất trong test.npz. Không tuning lại, không chọn seed, không gộp các phiên tích lũy. Kiểm tra hash với done.json, căn chỉnh theo ID, yêu cầu đúng 3.759 ID duy nhất và cùng nhãn ở 57 run. Dừng khi thiếu hoặc sai dữ liệu.
- Cụm là thành phần liên thông của các liên kết trùng chính xác và cặp SAME đã xác nhận trong kiểm toán DDR. Lập cụm trước khi lấy giao với tập test. Giữ singleton, không dùng RELATED hoặc cặp ứng viên chưa xác nhận. Kiểm tra ánh xạ ID và báo số cụm, số cụm nhiều ảnh và kích thước lớn nhất. Không suy diễn độc lập theo bệnh nhân.

## Phân tích chính

1. Dùng dự đoán cố định của từng run. Báo mean ± SD mẫu qua ba seed cho QWK, Macro-F1 (grade 0–4) và far-error (tỷ lệ |pred − y| ≥ 2). Hai metric đầu càng cao càng tốt, far-error càng thấp càng tốt. Với từng seed tính Δ = metric phương pháp − metric đối chứng. Lấy trung bình ba Δ, không gộp dự đoán. Dùng số chưa làm tròn.
2. Báo đủ 2 đối chứng (A0 và SLACE) × 18 phương pháp khác đối chứng × 3 metric = 108 so sánh. Bootstrap ghép cặp 10.000 lần cho từng đơn vị (ảnh, cụm). Như APTOS V2, khởi tạo lại numpy.default_rng(20261105) cho từng đơn vị. Lấy mẫu có hoàn lại đúng số đơn vị ban đầu, đưa vào toàn bộ ảnh của mỗi cụm được chọn theo bội số. Dùng chung mẫu cho mọi phương pháp và seed. Không lấy mẫu lại seed. Tính lại metric và trung bình chênh lệch từng lần. Báo CI percentile 2,5%–97,5% và số lần hợp lệ. Nếu không đủ 10.000 lần hợp lệ, dừng để kiểm tra và ghi lý do.
3. Với B = 10.000, p hai phía = min(1, 2 × (1 + min(số Δ* ≤ 0, số Δ* ≥ 0)) / (B + 1)). Holm riêng cho từng họ 18 so sánh cùng metric, đối chứng, tập và đơn vị. Không hiệu chỉnh chỉ trên 21 nhãn. CI chưa hiệu chỉnh dùng để mô tả.
4. Robust khi p Holm < 0,05 ở cả hai đơn vị và cả ba Δ theo seed cùng dấu nghiêm ngặt. Gán robust_better hoặc robust_worse theo hướng có lợi của metric, còn lại insufficient_evidence. Không diễn giải thiếu bằng chứng là tương đương.

## Quy tắc kết luận đã chọn trước cho 21 nhãn

- R (replicated) khi DDR robust cùng chiều APTOS.
- S (same sign) khi Δ trung bình cùng dấu nhưng DDR chưa robust.
- V (reversed) khi DDR robust ngược chiều APTOS.
- O (opposite sign) khi Δ trung bình trái dấu nhưng DDR chưa robust. Nếu Δ bằng đúng 0, ghi Z (không có hướng) riêng. O và Z không được tính là V. Đây là phần chi tiết hóa trường hợp chưa đủ bằng chứng trong mục 6.2 theo bản V1 mục 2.5.

Báo từng dòng và tổng R + S + V + O + Z = 21, tách nhóm 6 cải thiện và 15 suy giảm. Ngưỡng diễn giải chọn trước là có ít nhất một đảo chiều robust. Không dùng ngưỡng đa số và không coi 21 phép so sánh là 21 quan sát độc lập.

- V ≥ 1. “Có V/21 khác biệt đảo chiều robust trên DDR và R/21 khác biệt lặp lại. Hướng tác động không nhất quán giữa hai bộ dữ liệu ở các so sánh đảo chiều.”
- V = 0 và R = 21. “Cả 21 khác biệt lặp lại trên DDR theo tiêu chí đã chốt.”
- V = 0 và 0 < R < 21. “R/21 khác biệt lặp lại. Chưa phát hiện đảo chiều robust. Các nhãn còn lại chưa đủ bằng chứng để xác nhận lặp lại.”
- V = 0 và R = 0. “Chưa xác nhận được khác biệt nào lặp lại hoặc đảo chiều robust trên DDR.”

## Phân tích phụ và đầu ra

Áp dụng [mặt nạ đã khóa](../../data_quality/sensitivity_exclude_test.csv) cho đúng 10 ID test, còn 3.749 ảnh. Lặp lại quy trình trong các họ Holm riêng, báo thay đổi Δ và nhãn, giữ kết luận chính trên 3.759 ảnh. Báo recall theo grade trung bình qua seed kèm CI percentile bootstrap ảnh và cụm 95%, nêu số lần hợp lệ nếu thiếu grade. Mô tả ECE 15 bin đều trước và sau temperature scaling, không kiểm định. Đối chiếu mô tả với Stelter et al. sau khi xác minh tập test, khác biệt train và metric, không kiểm định chéo. Báo giới hạn về trùng sót, số mẫu từng grade, một split và ba seed cố định.

Lưu ddr_metrics.csv (57 dòng), ddr_robust.csv (108 dòng subset all), bảng 21 nhãn, chi tiết bootstrap ảnh/cụm và bảng phụ riêng. Ghi commit kế hoạch, phiên bản code, hash đầu vào, cấu hình, seed và số lần bootstrap. Kiểm tra quy tắc O/Z khi tích hợp script bài báo.

## Danh sách APTOS cố định

Δ theo đơn vị gốc, hiển thị 6 chữ số thập phân. Phân loại bằng giá trị gốc.

| Method | Reference | Metric | Δ APTOS | Decision |
|---|---|---|---:|---|
| CE_OVERSAMPLING | A0 | QWK | -0.008191 | robust_worse |
| SORD | A0 | Macro_F1 | -0.030416 | robust_worse |
| CORAL | A0 | Macro_F1 | -0.052132 | robust_worse |
| NULS | A0 | far_error | -0.006698 | robust_better |
| SORD | A0 | far_error | -0.011071 | robust_better |
| CDW_CE | A0 | far_error | -0.006233 | robust_better |
| A3 | SLACE | QWK | -0.009095 | robust_worse |
| A4 | SLACE | QWK | -0.007820 | robust_worse |
| CE_OVERSAMPLING | SLACE | QWK | -0.011260 | robust_worse |
| LOGIT_ADJUSTMENT | SLACE | QWK | -0.008953 | robust_worse |
| A8 | SLACE | Macro_F1 | -0.018332 | robust_worse |
| LOGIT_ADJUSTMENT | SLACE | Macro_F1 | -0.022457 | robust_worse |
| NULS | SLACE | Macro_F1 | -0.029641 | robust_worse |
| SORD | SLACE | Macro_F1 | -0.039186 | robust_worse |
| CORAL | SLACE | Macro_F1 | -0.060902 | robust_worse |
| CDW_CE | SLACE | Macro_F1 | -0.028137 | robust_worse |
| CE_OVERSAMPLING | SLACE | far_error | 0.006047 | robust_worse |
| FOCAL | SLACE | far_error | 0.005861 | robust_worse |
| NULS | SLACE | far_error | -0.005117 | robust_better |
| SORD | SLACE | far_error | -0.009489 | robust_better |
| CDW_CE | SLACE | far_error | -0.004652 | robust_better |
