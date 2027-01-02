# DDR final benchmark

Thư mục này chứa mã và kết quả đối chiếu 21 kết luận từ APTOS trên DDR. Phân tích mang tính thăm dò. Kế hoạch được ghi trong Git riêng sau huấn luyện, trước lần đối chiếu đầu tiên và được đưa lên nhánh chính sau khi đã xem kết quả. Xem Analysis_plan.md.

## Tái lập

Cần Git có commit 4c2d9f44d95634f6a3ee19091912bc572374e749, Python 3.12 và 137 đường dẫn trong inputs.txt. Từ thư mục này, chạy trong CMD với môi trường riêng ngoài kho.

```bat
py -3.12 -m venv D:\NCKH\venv_ddr
D:\NCKH\venv_ddr\Scripts\python.exe -m pip install -r requirements.txt
D:\NCKH\venv_ddr\Scripts\python.exe Code\run.py
```

Code/run.py lấy dữ liệu từ Git, chạy Code/analysis.py và Code/make_tables.py trong thư mục tạm rồi gọi Code/check.py. PASS nghĩa là 10 bảng CSV, các trường kiểm toán đã chọn và 6 file LaTeX khớp với bản lưu theo tiêu chí trong mã. Kết quả tạm được dọn sau khi chạy. Giữ Results và Tables để đối chiếu. Không cần GPU, huấn luyện lại hay thư mục phân tích cũ.

## Đọc kết quả

- Results/ddr_metrics.csv chứa 19 phương pháp × 3 seed (42, 43, 44). Xem thêm means.csv và recall.csv.
- Results/ddr_robust.csv chứa 108 so sánh với A0 và SLACE trên QWK, Macro-F1 và far_error. Chênh lệch bằng phương pháp trừ đối chứng, trung bình qua seed. Với far_error, giá trị thấp hơn tốt hơn.
- Bootstrap ghép cặp 10.000 lần theo ảnh và theo cụm, seed 20261105. Hiệu chỉnh Holm theo nhóm 18 phép so sánh cho từng chỉ số, đối chứng và đơn vị lấy mẫu. Kết luận robust cần p đã hiệu chỉnh dưới 0,05 ở cả hai đơn vị và cùng hướng ở cả ba seed.
- Results/replication.csv đối chiếu 21 kết luận APTOS. Có 12 kết luận tái lập (R), 7 cùng dấu nhưng chưa đủ bằng chứng (S), 2 trái dấu nhưng chưa đủ bằng chứng đảo chiều (O), 0 đảo chiều robust (V) và 0 chênh lệch bằng 0 (Z).
- Results/sensitivity loại 10 ảnh khỏi 3.759 ảnh test, còn 3.749 ảnh. Cả 21 nhãn giữ nguyên. Trong 108 so sánh, FOCAL so với A0 trên QWK đổi từ robust_worse sang insufficient_evidence.
- Results/audit.json lưu thông tin truy vết. Tables/numbers.tex và 5 bảng LaTeX phục vụ bản thảo. DDRAuditSame và DDRCPUpper còn chờ kiểm toán 200 ảnh DDR.
