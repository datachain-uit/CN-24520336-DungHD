# N6 · Kiểm toán chất lượng ảnh APTOS

- quality.csv lưu chỉ số chất lượng và cờ phân vị của 3.662 ảnh. Metadata S0 nằm tại ../../splits/acquisition_groups.csv.
- review_form_round1.csv và review_form_round2.csv là hai phiếu của cùng một người chấm. Lượt đầu chưa ghi lý do. Lượt hai được rà soát sau khi xem thống kê tổng hợp lượt đầu. Dấu tiếng Việt của phần lý do được phục hồi theo ngữ cảnh. Các cột trống do Excel thêm đã được bỏ.
- review_key.csv ánh xạ case sang id_code và thông tin chọn mẫu. Giữ riêng khỏi phiếu khi chấm.
- reviewed.csv ghép phiếu lượt hai với key theo case. changed_decisions.csv lưu 20 mã thay đổi quyết định giữa hai lượt.
- manifest.json ghi seed, ngưỡng, nguồn và mã băm. Không thay đổi S0.
