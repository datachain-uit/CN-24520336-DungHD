"""Update the existing APTOS README in place; run from repository root."""
from pathlib import Path

path = Path('notebooks/aptos/baselines/README.md')
text = path.read_text(encoding='utf-8')
marker = '## 14. CORAL v2 — QĐ36/N44 (10/12/2026)'
if marker in text:
    print('CORAL v2 is already documented. No changes made.')
    raise SystemExit(0)
replacements = [
    ('**Trạng thái cập nhật 06/12/2026:** hoàn thành thực nghiệm và phân tích thống kê APTOS theo QĐ31.', '**Trạng thái cập nhật 10/12/2026:** CORAL v2 (QĐ36/N44) đã hoàn thành; các bảng thống kê 06/12 theo QĐ31 là bản lịch sử dùng CORAL v1, đang chờ tái phân tích N46/N47.'),
    ('## 10. Tổng hợp 19 phương pháp × 3 seed và quy tắc báo cáo', '## 10. Tổng hợp 19 phương pháp × 3 seed và quy tắc báo cáo\n\n**Lưu ý:** các số liệu và p-value ở mục này phản ánh bản 06/12 với CORAL v1. Không sử dụng như kết quả chính sau QĐ36; N46 yêu cầu B=10.000 và cluster bootstrap trên cả ba seed, N47 yêu cầu báo cáo trade-off.'),
    ('| 7 | CORAL | Code N41 đã sửa; 3 seed × 5 fold — hoàn thành |', '| 7 | CORAL | v1 lưu lịch sử; v2 QĐ36/N44 đã hoàn thành, xem Mục 14 |'),
    ('- [ ] Đồng bộ Chương 6.2.7 và 6.3 trên Docs với code đã chạy; không sửa giao thức huấn luyện đã khóa.', '- [x] Đồng bộ Chương 6.2.7 và 6.3 trên Docs theo N41/QĐ35 và bổ sung QĐ36 (10/12); giữ giao thức/artefact v1 trong lịch sử.'),
    ('**Phạm vi còn lại:** H5 Device Probe, cập nhật Chương 6 theo N41/QĐ35, hồ sơ N26/N43, R3/Y3/N14–N17, N36, contributions/claims/Hình 1 và M1; DDR chưa chạy.', '**Phạm vi còn lại:** N46/N47 (tái phân tích với CORAL v2), H5 Device Probe, hồ sơ N26/N43, contributions/claims/Hình 1 và M1; DDR chưa chạy. Các mục tài liệu khác theo Reviewer-Comments hiện hành.'),
    ('- [ ] Xác minh PDF/Markdown Chương 6 và đồng bộ nội dung Docs sau sửa N41/QĐ35.', '- [ ] Nội dung Docs Chương 6 đã đồng bộ N41/QĐ35/QĐ36; còn xác minh/cập nhật PDF hoặc Markdown lưu trong repo nếu cần.'),
]
for before, after in replacements:
    if before not in text:
        raise SystemExit(f'README changed: cannot find anchor {before!r}. No file written.')
    text = text.replace(before, after, 1)
section = '''

## 14. CORAL v2 — QĐ36/N44 (10/12/2026)

**Hoàn thành thực nghiệm:** [notebook](./CoralV2/aptos_coral_v2.ipynb), [CPU_TEST 47/47](./CoralV2/evidence/cpu_tests.json), [output EVAL](./CoralV2/EVAL/aptos_coral_v2/), [manifest](./CoralV2/EVAL/aptos_coral_v2/CORAL_V2_EVAL_manifest.json), [selection lock](./CoralV2/EVAL/aptos_coral_v2/selection_lock_coral_v2.json), [tuning summary](./CoralV2/EVAL/aptos_coral_v2/tuning_summary.csv), [OOF mean/SD](./CoralV2/EVAL/aptos_coral_v2/summary/oof_mean_sd.csv).

- Code trước tuning: [`1deab14d`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/1deab14d1d129e00e1209af5312b9065e1e22540); lock trước eval: [`0b33c3db`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/0b33c3dbe9e374f96429cbb1e134b9dab0604a05); lưu EVAL: [`da6394dd`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/da6394dd172dea80325db80ed8d0b9a41c69c41b).
- Khởi tạo bias từng fold từ logit(P_train(y>j)), AdamW bias riêng lr=1e-4 × m, weight decay=0; backbone/score giữ nguyên. Loss tổng BCE K−1 ngưỡng, decoder raw đếm ngưỡng; chiếu xác suất đơn điệu phục vụ metric xác suất. S0 và 18 phương pháp không đổi.
- Tuning chỉ Validation fold 0 seed 42: m=1,10,100, mở biên 300; m=300 được chọn theo smoothed QWK 0.934313 (Val QWK 0.937189, NLL 0.465619). Không mở thêm biên.

### Tái lập

1. Mở `CoralV2/aptos_coral_v2.ipynb`, gắn APTOS và S0-v1.0 như GĐ2. Chạy `CPU_TEST`, 47 PASS/0 FAIL/0 SKIP.
2. Giữ nguyên code, điền `CODE_COMMIT` bằng SHA commit nguồn đã khóa, chạy `CORAL_V2_TUNING` trên T4×2. Commit selection lock trước EVAL; không sử dụng Test để chọn m.
3. Chạy `CORAL_V2_EVAL`, điền `SELECTION_LOCK_COMMIT`, gắn output tuning vào `RESUME_ROOT` (thư mục chứa `coral_v2_workspace.txt`). 14 run mới + checkpoint fold0/seed42 = 15 eval, 3 OOF. Nếu phiên ngắt, resume từ output mới nhất, không đổi protocol/seed.
4. Lưu `summary/oof/CORAL_s{42,43,44}.npz`, bảng metric, manifest, log và history của từng job. Kiểm tra cùng S0, đủ 3583 ảnh/OOF.

| Metric (all S0, mean 3 seed) | CORAL v1 (lịch sử) | CORAL v2 |
|---|---:|---:|
| QWK | 0.8582 ± 0.0067 | 0.9124 ± 0.0014 |
| Accuracy | 72.79% | 82.71% |
| Macro-F1 | 0.5117 | 0.6495 |
| Far-error | 7.27% | 3.22% |
| ECE15 raw | 21.59% | 4.74% |
| ECE15 scaled | 16.89% | 2.91% |
| Recall grade 3 | 19.57% | 30.81% |
| Recall grade 4 | 72.85% | 57.45% |

Giữ CORAL v1 trong phụ lục (sai lệch cấu hình bias); dùng 3 OOF v2 thay đúng 3 OOF v1 trong bảng chính, vẫn 19 phương pháp và 57 OOF. Không chạy lại 18 phương pháp. N46 (B=10.000, paired/cluster bootstrap cả 3 seed, Holm), N47 và H5 chưa hoàn thành. Kết quả trên là mô tả, không chứng minh ưu thế thống kê hoặc tác động riêng của một thay đổi. Checkpoint .pt không có trong output GitHub đã tải; giữ bản Kaggle để tái lập. Không thay CODE_COMMIT hoặc lock commit bằng commit README.

Tài liệu: [Chương 6](https://docs.google.com/document/d/10dDtXXlwZxqU4C-ggS37hYcyEYphIrCSmVReYypjBK8/edit), [Result.xlsx](https://docs.google.com/spreadsheets/d/1w9n7lBz1yfsBScXRZcWMFTwyDZr8QCSu/edit), [Reviewer-Comments](https://docs.google.com/spreadsheets/d/1hv6yBUNWxB7WYhE0Dw0jR1sFybieFtUN/edit), [phụ lục bản thảo](https://docs.google.com/document/d/1Kkz-_Se7Rf1MR7nFIympK8KwtUiW93qElix_tz-_tgA/edit?tab=t.2pama4nvsf79).
'''
path.write_text(text.rstrip() + section + '\n', encoding='utf-8')
print(f'Updated {path}; inspect with git diff before commit.')
