# APTOS 2019 — Benchmark 19 phương pháp cho phân độ bệnh võng mạc đái tháo đường

**Trạng thái cập nhật 10/12/2026:** CORAL v2 (QĐ36/N44) đã hoàn thành; các bảng thống kê 06/12 theo QĐ31 là bản lịch sử dùng CORAL v1, đang chờ tái phân tích N46/N47. Đây là benchmark có kiểm soát, không tuyên bố phương pháp đề xuất vượt trội.

- GĐ1 seed 42: [`aptos_mvp.ipynb`](./FullTrainAptosGD1/OneSeed/aptos_mvp.ipynb) (trước đây là `code-fixed-4.ipynb`).
- GĐ1 seed 43/44 (N40): [`aptos_mvp_N40_seed_eval_t4x2.ipynb`](./FullTrainAptosGD1/TwoSeedRemained/aptos_mvp_N40_seed_eval_t4x2.ipynb); [manifest chạy thật](./FullTrainAptosGD1/TwoSeedRemained/N40_EVAL/aptos_mvp_n40/N40_manifest.json).
- GĐ2: [`aptos_gd2_9baselines.ipynb`](./FullTrainAptosGD2/aptos_gd2_9baselines.ipynb); [manifest](./FullTrainAptosGD2/GD2_EVAL/aptos_gd2/GD2_EVAL_manifest.json).
- Phân tích cuối (CPU): [`aptos_final_benchmark_analysis.ipynb`](./aptos_final_benchmark_analysis.ipynb); [output APTOS_FINAL_BENCHMARK](./APTOS_FINAL_BENCHMARK/).
- [Giao thức GĐ2 — Chương 6](https://docs.google.com/document/d/10dDtXXlwZxqU4C-ggS37hYcyEYphIrCSmVReYypjBK8/edit); [Báo cáo GĐ1](https://docs.google.com/document/d/1CmaMEctIKt4Ad3p2U_lu5PZi4le1hZkjS92mlHHGw2o/edit); [Báo cáo tổng hợp 19 phương pháp](https://docs.google.com/document/d/1BuZw5Z61IphZW7YoMm-N5DOQSZzqsBF2Z00XcdZh0-M/edit).
- [Reviewer-Comments](https://docs.google.com/spreadsheets/d/1hv6yBUNWxB7WYhE0Dw0jR1sFybieFtUN/edit); [giao thức S0](../../../data/aptos/README.md); [thư mục baselines trên Drive](https://drive.google.com/drive/folders/1opJYK1jUeUKADwqu8SjLzRHht6gWGdv2).

## 1. Tổng quan

So sánh 19 hàm loss/cơ chế xử lý mất cân bằng và quan hệ thứ tự trong phân độ DR 5 mức trên APTOS 2019. Giữ cố định dữ liệu S0-v1.0, ResNet50, quy trình lựa chọn checkpoint và đánh giá.

| Giai đoạn | Phương pháp | Kết quả đánh giá fold | OOF | Trạng thái |
|---|---|---:|---:|---|
| GĐ1 seed 42 | A0, A3, A4, A6, A8, A9, A11, A12, SLACE, CORN | 50 | 10 | Hoàn thành |
| GĐ1 seed 43/44 | Cùng 10 phương pháp, dùng selection lock | 100 | 20 | COMPLETED, mock_only=false |
| GĐ2 | 9 baseline ở Mục 8 | 135 | 27 | COMPLETED |
| Tổng | 19 phương pháp × 3 seed × 5 fold | 285 | 57 | complete_19 |

Mỗi OOF phủ 3.583 ảnh S0, mỗi ảnh xuất hiện đúng một lần trong test của một fold. Tuning chỉ sử dụng Train/Validation fold 0, seed 42; các seed mới không tuning lại. 285 là số kết quả đánh giá method × seed × fold, không phải số lượt tuning bổ sung. Phân tích cuối tái lập trên Kaggle CPU.

**Phạm vi còn lại:** N46/N47 (tái phân tích với CORAL v2), H5 Device Probe, hồ sơ N26/N43, contributions/claims/Hình 1 và M1; DDR chưa chạy. Các mục tài liệu khác theo Reviewer-Comments hiện hành. Không thay đổi dữ liệu S0, selection lock hoặc các kết quả đã khóa.

## 2. Môi trường và siêu tham số của MVP (seed 42)

Cấu hình dưới đây được lấy từ `FullTrainAptosGD1/OneSeed/FullTrain/config.json` của phiên FULL_TRAIN đã hoàn thành, **không chỉ từ giá trị mặc định lúc khởi tạo CONFIG**.

| Hạng mục | Giá trị |
|---|---|
| Nền tảng | Kaggle, **1 × NVIDIA Tesla T4** (`cuda:0`) |
| Backend | Single GPU, **không DataParallel** |
| Backbone | ResNet50 pretrained; đầu ra 5 logits, riêng CORN có 4 logits |
| Seed | `42` |
| Kích thước đầu vào | `384 × 384` |
| Batch size | `32`; `num_workers=2` |
| Optimizer | AdamW, `lr=1e-4`, `weight_decay=1e-4` |
| Thời gian huấn luyện | Tối đa 50 epoch; early stopping patience 10 |
| AMP / gradient clipping | AMP bật; `grad_clip_norm=5.0` |
| BatchNorm | **`freeze_bn=True`** sau khi chọn trên Validation fold 0; affine parameters vẫn được cập nhật |
| Augmentation train | Lật ngang/dọc (mỗi phép `p=0.5`), xoay ±15°, brightness/contrast ±10% |
| Bộ đệm ảnh | Resize và lưu `uint8 .npy` trên đĩa, đọc bằng `memmap`; `pin_memory=False`, `persistent_workers=False` |
| PyTorch / torchvision đã ghi nhận | `2.11.0+cu130` / `0.26.0+cu130`; CUDA 13.0 |

**Lưu ý BatchNorm:** CONFIG khởi tạo `freeze_bn=False` để phục vụ bước lựa chọn True/False. Quyết định đã khóa cho phiên MVP là `True`; không được suy luận cấu hình chạy thực tế chỉ từ giá trị khởi tạo.

Cài phụ thuộc tham chiếu từ thư mục gốc repository:

```bash
python -m pip install -r notebooks/aptos/baselines/requirements.txt
```

`requirements.txt` là bản ghi tham chiếu. Khi làm việc trên Kaggle, nên kiểm tra Torch/torchvision và CUDA đã được cài sẵn trước khi thay thế để tránh làm mất tương thích GPU. Lưu thông tin Python, driver, CUDA và các phiên bản package cho những lần chạy mới.

## 3. Dữ liệu và bộ chia S0-v1.0

Cần gắn hai nguồn dữ liệu:

1. **APTOS 2019 Blindness Detection:** `train.csv` và `train_images/` (3.662 ảnh train nguồn); không dùng `test_images/` của cuộc thi làm Test nội bộ.
2. **S0-v1.0 đã phê duyệt:** `S0_ROOT` trỏ tới thư mục cha chứa `splits/`, `data_quality/`, `reproducibility/`.

```text
S0_ROOT/
├── splits/
│   ├── splits.json
│   ├── clusters.csv
│   ├── acquisition_groups.csv
│   └── sensitivity_test_masks_preregistered.csv
├── data_quality/
│   ├── image_manifest.csv
│   └── excluded_images.csv
└── reproducibility/
    ├── s0_version_manifest.json
    ├── file_hashes.json
    └── sensitivity_preregistration.json
```

- **SHA-256 của `splits/splits.json`:** `d53328d2a012c6b32d658b89494092b5deaf27b90258191362dc1695394e27ca`
- **Protocol hash của phiên FULL_TRAIN:** `b05fb5b13a809e229cff02b30239be1ef3642593a5760350f94e841336b6f59b`
- **Số ảnh eligible:** 3.583, mỗi ảnh nằm trong Test của đúng một fold khi ghép OOF.

`FULL_TRAIN` yêu cầu manifest `status="approved_frozen"`, `official=true`, có `advisor_approval_ref` và kiểm tra mã băm của dữ liệu liên quan. **Không tự chia lại tập hoặc bỏ qua cổng phê duyệt S0.** Thư mục Kaggle `/kaggle/input` chỉ đọc; nếu dữ liệu S0 được cập nhật hợp lệ, phải đồng bộ phiên dataset nguồn tương ứng.

## 4. Các chế độ thực thi của MVP

| `MODE` | Chức năng | Kết quả |
|---|---|---|
| `MOCK_TRAIN` | Kiểm tra luồng dữ liệu và huấn luyện ngắn với ảnh thật trên fold 0 | Log và metric thử nghiệm; không thay thế kết quả chính thức |
| `SANITY_CHECK` | Overfit 32 ảnh Train bằng A0/A8 (tối đa 200 steps), thử shuffled labels bằng A0 (10 epoch) | `sanity_report.json`; không đánh giá Test |
| `FULL_TRAIN` | Chọn BatchNorm, tinh chỉnh/khóa lựa chọn, đánh giá 5 fold và tổng hợp OOF | Checkpoint, prediction, metric, CSV, log |
| `SEED_EVAL` **(N40 — đã triển khai ở notebook riêng)** | Dùng siêu tham số đã khóa của MVP, chạy **seed 43 hoặc 44** trên đủ 5 fold, **không tuning lại** | Output riêng từng seed, `config.seed` tương ứng, checkpoint và OOF NPZ để GĐ2 import |

`FULL_TRAIN` có hai giai đoạn:

1. **`TUNING_ONLY`:** chỉ sử dụng Train/Validation fold 0; tạo `bn_selection.json` và `selection_lock.json`, sau đó dừng để khóa và lưu dấu vết lựa chọn trước Test.
2. **`MVP_AFTER_LOCK`:** xác minh selection lock đã được commit trước khi đánh giá Test; khôi phục output tuning phù hợp qua `RESUME_ROOT`, tái sử dụng checkpoint đã chọn ở fold 0, chạy các fold còn lại và tổng hợp OOF.

### Quy trình seed 43 và 44 — `SEED_EVAL` (N40)

Đã triển khai trong [`aptos_mvp_N40_seed_eval_t4x2.ipynb`](./FullTrainAptosGD1/TwoSeedRemained/aptos_mvp_N40_seed_eval_t4x2.ipynb), độc lập với MVP seed 42. MOCK PASS; manifest chạy thật xác nhận 100/100 lượt. Quy trình tái lập:

1. Sử dụng notebook N40 và CONFIG SEED_EVAL cho seed 43/44, **thư mục output riêng** cho từng seed. Giữ nguyên nguồn APTOS, S0, tiền xử lý, backbone và điều kiện huấn luyện đã khóa.
2. Đọc `selection_lock.json` của MVP từ commit đã khóa (`b2875b9`), đối chiếu SHA-256 của file và sử dụng đúng lựa chọn siêu tham số/BatchNorm; **không tìm lại siêu tham số trên seed mới**.
3. Huấn luyện **đủ 5 fold, bao gồm fold 0**, cho 10 phương pháp MVP. Khác với seed 42 đã chọn checkpoint fold 0 trong lúc tuning, seed 43/44 cần huấn luyện lại fold 0 từ đầu với seed tương ứng.
4. Dùng Validation từng fold để chọn checkpoint và hiệu chỉnh temperature theo giao thức đã khóa; chỉ đánh giá Test sau khi đáp ứng các điều kiện truy vết/selection lock; không thay đổi quy tắc chọn mô hình.
5. Lưu `config.json` có `config.seed`, các checkpoint, dự đoán validation/test, `predictions/<method>_oof.npz` cho cả 10 phương pháp và log. Mỗi OOF cần phủ đủ **3.583 ảnh**, mỗi ảnh xuất hiện đúng một lần; các trường dữ liệu phải đọc được bằng hàm `import_mvp` của notebook GĐ2.
6. Trước khi huấn luyện GPU, chạy MOCK **2 epoch trên ảnh giả** và xác minh OOF được `import_mvp` đọc thành công (N40). Chỉ khẳng định tính năng đã hỗ trợ sau khi sửa code, kiểm thử và commit.

**Nguyên tắc bất biến:** kết quả seed 42 đã hoàn thành là mốc tham chiếu; không ghi đè hay sửa trực tiếp kết quả đó để tạo seed 43/44. Các seed có output/metadata riêng để tránh lẫn artifact.

Ví dụ đường dẫn nguồn trong phiên Kaggle đã chạy:

```python
DATA_ROOT = '/kaggle/input/competitions/aptos2019-blindness-detection'
S0_ROOT = '/kaggle/input/datasets/bondyyyyy/splitaptos/aptos'
OUTPUT_ROOT = '/kaggle/working/output'
DISK_CACHE_ROOT = '/kaggle/working/aptos_image_cache'
```

Trước khi chọn **Save Version → Save & Run All**, kiểm tra `MODE`, `FULL_TRAIN_STAGE`, `RESUME_ROOT`, `SELECTION_LOCK_COMMIT`, `GIT_COMMIT`, `WEIGHTS_PATH` và các dataset đã gắn. **Không dùng lại đường dẫn resume của phiên cũ một cách máy móc**: nguồn phải chứa `metric.json` và các artifact đúng S0, cấu hình, protocol và giai đoạn. Khi `WEIGHTS_PATH=None`, môi trường cần có pretrained ResNet50 tương ứng trong cache hoặc khả năng tải weights.

## 5. Cấu trúc output FULL_TRAIN của MVP

Thư mục kết quả chính thức nằm tại `/kaggle/working/output/FULL_TRAIN/`:

```text
FULL_TRAIN/
├── checkpoints/
│   └── <run_id>/best.pt
├── predictions/
│   ├── <run_id>_validation.npz
│   ├── <run_id>_test.npz
│   └── <method>_oof.npz
├── bn_selection.json
├── selection_lock.json
├── config.json
├── metric.json
├── training.log
├── fold_results.csv
├── fold_results_scaled.csv
├── summary.csv
└── qwk.png
```

| Artifact | Mục đích |
|---|---|
| `checkpoints/<run_id>/best.pt` | Trọng số tốt nhất, epoch và signature; sử dụng để nạp mô hình, inference và trích xuất đặc trưng |
| `checkpoints/<run_id>/last.pt` | Trạng thái optimizer, scheduler, scaler, RNG để resume khi run chưa hoàn tất; thường bị xóa sau khi run hoàn thành |
| `predictions/*_validation.npz` | `ids`, `y`, `p`, `pred` trên Validation; phục vụ lựa chọn và temperature scaling |
| `predictions/*_test.npz` | Dự đoán Test; thêm `p_scaled`, `pred_scaled` để đánh giá trước/sau hiệu chỉnh |
| `predictions/<method>_oof.npz` | Dự đoán Test ghép từ 5 fold; cơ sở tái tính QWK, F1, CI bootstrap, kiểm định ghép cặp và phân tích phân nhóm |
| `bn_selection.json` | Kết quả và quy tắc lựa chọn BatchNorm |
| `selection_lock.json` | Siêu tham số và `run_id` được chọn trên Validation fold 0, cùng chữ ký/hash của artifact |
| `config.json` | Cấu hình thực thi, S0, protocol, phần cứng và nguồn gốc phiên chạy |
| `metric.json` | Trạng thái từng run/fold, SHA-256, kết quả OOF, CI, so sánh và kiểm định |
| `fold_results.csv`, `fold_results_scaled.csv` | Metric từng fold trước và sau temperature scaling |
| `summary.csv`, `qwk.png` | Bảng và biểu đồ tổng hợp |
| `training.log` | Lịch sử huấn luyện, validation, AMP overflow, thời gian và resume |

**Chú ý về tên checkpoint fold 0:** notebook dùng lại trial đã chọn, không bắt buộc có thư mục `<method>_fold_0`. Ví dụ A8 dùng `A8_trial_1`, còn A0 dùng `bn_true`; ánh xạ chính thức nằm trong `selection_lock.json` và `metric.json`.

Kết quả đã chọn gồm **50 method × fold**, tương ứng **50 `best.pt`**, **50 Validation NPZ**, **50 Test NPZ** và **10 OOF NPZ**. Số checkpoint/Validation NPZ tổng cộng có thể lớn hơn 50 vì còn các trial tuning và hai cấu hình BatchNorm. File `aptos_image_cache/` là cache tạm, không phải một phần của kết quả cần lưu trữ lâu dài.

## 6. Truy vết phiên chạy và lưu trữ kết quả

| Mốc | Commit hoặc minh chứng |
|---|---|
| MVP khóa lựa chọn (trước Test) | [`b2875b9`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/b2875b9d59b3566c404d93c35b680c264fbb3719) |
| MVP seed 42 chạy FULL_TRAIN | [Kaggle code-fixed-4, scriptVersionId 372426098](https://www.kaggle.com/code/xiayu05/code-fixed-4/output?scriptVersionId=372426098) |
| MVP seed 42 lưu output | [`91711b9`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/91711b9636827152770a9862241249d43232fc1d); [FullTrain](./FullTrainAptosGD1/OneSeed/FullTrain/) |
| Đồng bộ tài liệu, hồ sơ N37/N43 | [`3c31bc1`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/3c31bc121604d65bc26a08cf3c5f87dd07be38eb) |
| GĐ2 code thực thi, N39/N41/N42/QĐ35 | [`0235697`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/0235697e6fa8c89afb799a2925bba28279eb1b7f) |
| GĐ2 khóa lựa chọn | [`8699958`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/8699958d943a517805d0afe78e26ae09e98734fa) |
| GĐ2 lưu output | [`20e2db5`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/20e2db5adcc1ef15343b7befb8ad6b7909d8b105) |
| Tái cơ cấu thư mục, code N40 và MOCK | [`c57cca7`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/c57cca768dff5b935bbb11f6544c2eb816c129dd) |
| N40 seed 43/44 lưu output chạy thật | [`3b66a5e`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/3b66a5ed2631cca0bed3a813a8532408ab484fbe) |
| Final benchmark — 15 file output | [`aebb9d5`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/aebb9d5a3a7e0c4ab82bd3ecdb7018de80572bd6) |

Commit nguồn thực thi và commit lưu output là hai mốc khác nhau. Không thay thế `CODE_COMMIT`/`SELECTION_LOCK_COMMIT` đã ghi trong manifest bằng commit README mới. Notebook seed 42 là bản chuẩn hóa của `code-fixed-4`; GĐ2 và N40 là notebook độc lập; phân tích cuối chỉ đọc OOF, không huấn luyện.

Lưu checkpoint seed 42, predictions NPZ, JSON, CSV và log ngoài Kaggle. Giữ checkpoint A0/A8/SLACE phục vụ H5. N40 có manifest, validation/test và OOF cho hai seed; không suy diễn rằng checkpoint N40 đã được lưu nếu chưa kiểm tra. Không xóa bản sao trên Drive.

## 7. Kiểm thử

Chạy từ thư mục gốc repository:

```bash
python -m pytest test/test_aptos_mvp.py test/test_aptos_mvp_disk_cache_fixed.py test/test_amp_overflow.py -v --tb=short -p no:cacheprovider
```

Lưu log trên Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force notebooks/aptos/baselines/FullTrainAptosGD1/evidence | Out-Null
python -m pytest test/test_aptos_mvp.py test/test_aptos_mvp_disk_cache_fixed.py test/test_amp_overflow.py -v --tb=short -p no:cacheprovider 2>&1 | Tee-Object -FilePath notebooks/aptos/baselines/FullTrainAptosGD1/evidence/aptos_mvp_pytest.log
```

Các bài test CPU đọc các hàm của notebook, không chạy `main()` và không cần ảnh APTOS, pretrained weights hay GPU. Bài `test_amp_overflow_cuda_t4x2` yêu cầu hai GPU CUDA và sử dụng DataParallel; nó có thể **SKIPPED** trên máy Windows và không phải bằng chứng kiểm thử GPU cho backend single-T4 của MVP. Chỉ báo cáo PASS khi đã chạy đúng bài test và kiểm tra log thực tế; không suy diễn kết quả GPU từ log CPU.


## 8. Giai đoạn 2 — 9 baseline còn lại (QĐ31, QĐ35)

**Notebook:** [`aptos_gd2_9baselines.ipynb`](./FullTrainAptosGD2/aptos_gd2_9baselines.ipynb)

**Giao thức được GVHD duyệt:** [Kịch bản thực nghiệm APTOS 2019, Chương 6](https://docs.google.com/document/d/10dDtXXlwZxqU4C-ggS37hYcyEYphIrCSmVReYypjBK8/edit)

**Căn cứ điều chỉnh:** [Review-2026-11-28 — QĐ33–QĐ35, N39–N42](https://docs.google.com/document/d/1QODY2XB_x6-G2HM53eNu9PsLx0CHoi-dIw24AeldPC8/edit)

| # | Baseline GĐ2 | Đánh giá |
|---:|---|---|
| 1 | CE + Oversampling | 3 seed × 5 fold — hoàn thành |
| 2 | Focal Loss | 3 seed × 5 fold — hoàn thành |
| 3 | Logit Adjustment | 3 seed × 5 fold — hoàn thành |
| 4 | NULS | 3 seed × 5 fold — hoàn thành |
| 5 | SORD | 3 seed × 5 fold — hoàn thành |
| 6 | CE-CS | 3 seed × 5 fold — hoàn thành |
| 7 | CORAL | v1 lưu lịch sử; v2 QĐ36/N44 đã hoàn thành, xem Mục 14 |
| 8 | CDW-CE / OLL | 3 seed × 5 fold — hoàn thành |
| 9 | Mean-Variance Loss | 3 seed × 5 fold — hoàn thành |

GĐ2 kế thừa S0 và giao thức huấn luyện/đánh giá của MVP, nhưng có pipeline riêng cho 9 baseline. Tuning chỉ thực hiện trên Validation fold 0, seed 42, sau đó khóa `selection_lock_gd2.json` trước khi chạy các fold còn lại. Phân tích cuối cùng yêu cầu OOF của **19 phương pháp × 3 seed**, trong đó seed 43/44 của 10 phương pháp MVP cần chế độ `SEED_EVAL` riêng (N40).

**Trạng thái 06/12/2026:** CPU_TEST đạt 45 PASS, 0 FAIL, 0 SKIP; GPU preflight đạt speedup 1,98× (62,19 → 123,21 ảnh/giây). Tuning và eval COMPLETED; selection lock đã commit trước eval. Các file minh chứng được liên kết bên dưới.

**Chốt trước khi thực nghiệm (QĐ35):** tinh chỉnh trên **fold 0, seed 42**, tối đa các trial trong lưới đã đăng ký của Chương 6, chỉ dùng validation để chọn. Với lưới đa chiều, nếu cần mở biên đúng quy tắc MVP: **SORD mở theo `s`**, **Mean-Variance mở theo `lambda1`** (×3 hoặc ÷3, tối đa một trial mở biên cho mỗi trường hợp được phép). **SLACE** là đối chứng mạnh nhất được chỉ định cố định cho họ so sánh thứ hai. Không bổ sung phương pháp mới ngoài 19 phương pháp khi chưa có quyết định thay đổi giao thức.

### Minh chứng điều kiện trước tuning GĐ2

- [x] N41: CORAL tổng BCE, chiếu đơn điệu xác suất, golden test và log bias trong code.
- [x] N42: tách training hash khỏi code phân tích.
- [x] QĐ35: CONFIG khai báo `BOUNDARY_AXES = {"SORD": "s", "MEAN_VARIANCE": "lambda1"}`.
- [x] N39: [CPU_TEST 45/45 PASS](./FullTrainAptosGD2/evidence/cpu_tests.json), 0 FAIL, 0 SKIP.
- [x] CODE_COMMIT: `0235697e6fa8c89afb799a2925bba28279eb1b7f`.
- [x] [GPU preflight](./FullTrainAptosGD2/evidence/preflight.txt): speedup 1,9813×.
- [x] [Selection lock GĐ2](./FullTrainAptosGD2/evidence/selection_lock_gd2.json) commit `8699958d943a517805d0afe78e26ae09e98734fa` trước eval.
- [x] [Tuning manifest](./FullTrainAptosGD2/evidence/GD2_TUNING_manifest.json) và [eval manifest](./FullTrainAptosGD2/GD2_EVAL/aptos_gd2/GD2_EVAL_manifest.json): COMPLETED.
- [x] Đồng bộ Chương 6.2.7 và 6.3 trên Docs theo N41/QĐ35 và bổ sung QĐ36 (10/12); giữ giao thức/artefact v1 trong lịch sử.

**Kế hoạch tài nguyên (không phải kết quả đã chạy):** GĐ2 có thể dùng hai GPU T4 cho **hai tiến trình độc lập**, mỗi tiến trình dùng một GPU, batch 32; không mặc định sử dụng `DataParallel`. Ước lượng theo Review: khoảng **82 GPU-giờ T4** cho phần còn lại. Mốc M1 **06/12/2026**, M2 **03/01/2027** (QĐ33).

## 9. Quy trình tái lập thực nghiệm (QĐ31, QĐ33–QĐ35)

Phần này giữ nguyên giao thức end-to-end để tái lập. Kết quả APTOS đã hoàn thành; không chạy lại nếu chỉ cần phân tích OOF. Đối chiếu mỗi giai đoạn với artifact và commit ở Mục 6 và 8.

| Giai đoạn | Công việc chuẩn | Điều kiện hoàn tất / minh chứng cần lưu |
|---|---|---|
| **A. Chốt code & giao thức** | Sửa CORAL (N41), phân tách hash huấn luyện/phân tích (N42), khai báo `BOUNDARY_AXES`; đồng bộ Chương 6 | Code, test, giao thức và commit hợp lệ |
| **B. Kiểm thử CPU** | `MODE = CPU_TEST` trên Kaggle với APTOS + S0 thật; kiểm tra loss, gradcheck, dữ liệu, resume/scheduler, đối chiếu MVP | `cpu_tests.json` có **0 FAIL, 0 SKIP**; log, `CODE_COMMIT` SHA 40 ký tự |
| **C. GPU preflight** | Đo throughput với 1 T4 và 2 T4; hai GPU phục vụ hai tiến trình độc lập, mỗi tiến trình một GPU | `preflight.json`; nếu speedup **< 1,3×** thì chuyển về 1 GPU |
| **D. Tuning 9 baseline** | Seed 42, **fold 0**; chỉ dùng Train/Validation; lưới và điều kiện mở biên theo Chương 6 | Log từng trial, lựa chọn siêu tham số, hash giao thức/huấn luyện |
| **E. Khóa lựa chọn GĐ2** | Ghi `selection_lock_gd2.json`, commit khóa trước run đầu tiên ở fold 1 | `SELECTION_LOCK_COMMIT` là SHA commit thật của khóa |
| **F. Đánh giá seed 42 GĐ2** | Dùng lại checkpoint đã chọn của fold 0, chạy **fold 1–4** của 9 baseline; không tuning theo Test | Checkpoint + Validation/Test NPZ + OOF 3.583 ảnh/phương pháp |
| **G. Đánh giá seed 43/44** | GĐ2: train lại **5 fold** cho 9 baseline với siêu tham số đã khóa; MVP: `SEED_EVAL` 10 phương pháp, **5 fold/seed**, không tuning lại | Kết quả phân biệt theo seed; OOF đủ 19 phương pháp × 3 seed |
| **H. Phân tích & viết bài** | Tái tính metric từ OOF, bootstrap ghép cặp, Holm, ablation/độ nhạy/phân nhóm theo giao thức; viết báo cáo và phương pháp | Bảng kết quả, p hiệu chỉnh, CI, các file thống kê, mã phân tích, bản thảo |

### Quy tắc đóng băng và định danh run

- Tách **`training_code.sha256`** cho code tác động đến huấn luyện (theo N42, các phần 01–06 và 08–14) khỏi hash của code phân tích/thống kê; hash huấn luyện tham gia `PROTOCOL`/job identity/selection lock, còn hash code phân tích lưu trong manifest. Sửa biểu đồ/thống kê **không** được khiến toàn bộ trial đã chạy mất hiệu lực.
- `CODE_COMMIT` là SHA **40 ký tự** của code và giao thức đã kiểm thử. Sau khi khóa, không sửa các phần huấn luyện đã băm; nếu bắt buộc thay đổi, lập phiên tuning/output mới và giải trình lý do.
- `selection_lock_gd2.json` cần commit trước khi chạy fold 1; `SELECTION_LOCK_COMMIT` phải tham chiếu đúng commit. Không đánh giá Test để chọn trial hoặc cải thiện siêu tham số.
- Mỗi seed, fold, phương pháp và trial phải có định danh riêng; lưu `config.seed`, `split_sha256`, `protocol_hash`/hash huấn luyện, nguồn checkpoint, log và manifest SHA-256 để nhận diện kết quả. Không nhập nhằng OOF seed 42/43/44.
- Có thể tiếp tục chạy khi phiên Kaggle bị ngắt thông qua checkpoint/Resume đúng cấu hình, nhưng phải kiểm chứng identity trước khi tiếp tục; không trộn run khác seed hoặc khác protocol.

### Dự toán GPU cho toàn bộ phần còn lại (theo Review-2026-11-28)

| Khối lượng | Số lượt / thời lượng tham chiếu | T4-giờ dự kiến |
|---|---:|---:|
| GPU preflight | Đo 1 GPU và 2 GPU | ≈ 0,5 |
| Tuning 9 baseline | 40 trial, tối đa 7 trial mở biên | ≈ 14 |
| MVP `SEED_EVAL` seed 43/44 | 10 phương pháp × 2 seed × 5 fold = **100 run** | ≈ 30 |
| GĐ2 eval | 9 baseline × (4 fold seed 42 + 5 fold seed 43 + 5 fold seed 44) = **126 run** | ≈ 38 |
| **Tổng** | Tối đa khoảng **273 run**, chưa tính preflight theo đơn vị epoch | **≈ 82 T4-giờ** |

Nếu chạy hai tiến trình độc lập trên T4×2 và đạt speedup khoảng 1,8–2,0×, thời gian thực tham khảo là **41–46 giờ**. Đây là **ước lượng kế hoạch**, không phải số giờ GPU thực đã dùng; cần ghi giờ thực tế vào `Log thay đổi` theo tuần.

## 10. Tổng hợp 19 phương pháp × 3 seed và quy tắc báo cáo

**Lưu ý:** các số liệu và p-value ở mục này phản ánh bản 06/12 với CORAL v1. Không sử dụng như kết quả chính sau QĐ36; N46 yêu cầu B=10.000 và cluster bootstrap trên cả ba seed, N47 yêu cầu báo cáo trade-off.

### Kết quả đã xác minh (06/12/2026)

- [Audit report](./APTOS_FINAL_BENCHMARK/audit_report.json): 263/263 PASS, 57 OOF, 285 lượt đánh giá raw (570 dòng raw/scaled); kiểm toán dự đoán và metadata, không kiểm tra độc lập ảnh gốc/trọng số checkpoint.
- [Statistics](./APTOS_FINAL_BENCHMARK/statistics.json): `complete_19`, bootstrap 2.000 lần, 324 so sánh, Holm theo family 18, A0/SLACE.
- [Bảng chính](./APTOS_FINAL_BENCHMARK/main_table.csv), [metric từng seed](./APTOS_FINAL_BENCHMARK/oof_seed_metrics.csv), [Mean ± SD](./APTOS_FINAL_BENCHMARK/oof_mean_sd.csv), [CI QWK](./APTOS_FINAL_BENCHMARK/oof_mean_qwk_ci.csv), [paired Holm](./APTOS_FINAL_BENCHMARK/paired_holm.csv), [M1 seed 42](./APTOS_FINAL_BENCHMARK/m1_seed42_paired_holm.csv), [confusion matrices](./APTOS_FINAL_BENCHMARK/confusion_matrices.json), [Critical Difference](./APTOS_FINAL_BENCHMARK/critical_difference.png).
- CORN QWK trung bình 0,9169 ± 0,0031; A12 Macro-F1 0,7129; SORD Far-error 2,47%. Không có phương pháp nào đạt tiêu chí vượt trội QWK so với A0 hoặc SLACE. SORD, NULS, CDW-CE giảm Far-error có ý nghĩa sau Holm so với cả hai đối chứng trên toàn S0. CD chỉ mô tả; không coi 15 fold × seed block là độc lập.
- [Báo cáo tổng hợp GĐ1 + GĐ2](https://docs.google.com/document/d/1BuZw5Z61IphZW7YoMm-N5DOQSZzqsBF2Z00XcdZh0-M/edit). Không đảo ngược QĐ30/QĐ5 từ kết quả ba seed. H5 và DDR chưa hoàn thành.

### Quy cách dữ liệu và metric đầu vào

- **19 phương pháp:** 10 phương pháp MVP và 9 baseline GĐ2; seed **42, 43, 44**, mỗi seed có **5 fold** trên cùng S0. Tổng hợp Test theo OOF, **3.583 ảnh/phương pháp/seed**, không tính trung bình metric của batch để thay thế metric toàn OOF.
- Mỗi `predictions/<method>_oof.npz` phải truy xuất được `ids`, `y`, `p`, `pred` và metadata nguồn (`config.seed`, S0 hash, commit/protocol); xác minh ảnh xuất hiện đúng một lần, nhãn/ID tương ứng giữa các phương pháp trước khi so sánh ghép cặp.
- Chỉ số chính: **Quadratic Weighted Kappa (QWK)** trên OOF. Báo cáo kèm **Macro-F1**, recall của Grade 3 và 4, CI/độ nhạy và các metric đã đăng ký trước trong giao thức. Giữ số liệu seed 42 của MVP làm mốc đối chiếu, không thay thế bằng seed mới.

### Kiểm định thống kê đã đăng ký trước

1. So sánh với các đối chứng theo hai họ (gồm đối chứng chung **A0** và đối chứng mạnh **SLACE** cho họ thứ hai theo QĐ35). Xác định chênh lệch `Δ` là **trung bình chênh lệch của ba seed**, không chỉ lấy seed tốt nhất.
2. Bootstrap ghép cặp với **2.000 lần** lấy mẫu ảnh; dùng **chung chỉ số ảnh** cho mọi phương pháp và seed trong một lần lấy mẫu. Lấy CI 95% và p hai phía (quy tắc cộng 1); không tráo cặp ảnh hoặc seed làm mất liên kết thống kê.
3. Hiệu chỉnh **Holm trong từng họ gồm 18 so sánh** của phân tích 19 phương pháp; chỉ kết luận một phương pháp "hơn" khi **đủ dữ liệu cả 19 phương pháp**, `p_Holm < 0,05` và chênh lệch **cùng dấu ở cả 3 seed**. Khi chưa đủ điều kiện chỉ mô tả xu hướng, không tuyên bố thắng có ý nghĩa.
4. Biểu đồ **critical difference** nếu tạo chỉ dùng để mô tả; không thay cho kiểm định trên OOF ghép cặp. Mọi bảng kết quả phải truy vết tới chính xác OOF/commit/manifest và không dùng nhãn "SOTA" không được chứng minh.

### Sản phẩm phân tích và bản thảo

- Bảng kết quả từng seed, trung bình/độ phân tán 3 seed, hiệu số so với A0 và SLACE, CI bootstrap, p thô/p Holm; thống kê recall theo Grade và các mặt nạ độ nhạy của S0.
- Bảng **19 phương pháp theo cơ chế** (đối chứng; mất cân bằng lớp; ordinal threshold/phân phối; ordinal cost/soft label; kết hợp cân bằng lớp–ordinal) kèm nguồn, công thức rút gọn, decoder, lưới siêu tham số và lựa chọn cuối khi có kết quả.
- Bản thảo **“Dataset and audit protocol”**: từ 3.662 ảnh train nguồn loại 79 ảnh theo QĐ22 còn 3.583, kiểm toán trùng tuyệt đối/gần trùng, kiểm tra chéo mù 65 cặp, chia 5 fold theo nhóm và mặt nạ độ nhạy. Báo cáo đúng kết luận QĐ34 về X13/X39.
- Báo cáo **M1 ngày 06/12/2026**: kết quả seed 42, Holm trong họ 8 so sánh của MVP, giả thuyết H1–H9, độ nhạy siêu tham số, probe H5, tiến độ kiểm thử/GPU, `00_contributions`, `03_claims` và Hình 1. **M2 ngày 03/01/2027**: kết quả 3 seed và bản nháp Phương pháp/Thiết lập thực nghiệm nếu hoàn tất theo QĐ33.

**Bảo trì README về sau:** thay vì đổi giao thức mô tả khi có run mới, hãy bổ sung bảng kết quả/manifest, commit thực thi, đường dẫn artifact và ngày hoàn thành vào log hoặc hồ sơ run. Chỉ cập nhật README nếu **giao thức chính thức thực sự thay đổi**, và ghi phiên bản quyết định của GVHD.

## 11. Kiểm tra chéo ảnh gần trùng — QĐ32, QĐ34, N43

Theo kết quả kiểm tra độc lập 65 cặp ảnh, **63/65 cặp thống nhất nhãn A/B/C (96,92%)**, Cohen's κ ≈ **0,919** (CI 95% bootstrap khoảng **0,803–1,000**). Cả 65/65 cặp đều thống nhất ở mức **có liên kết (A/B) so với không xác nhận liên kết (C)**.

Hai trường hợp bất đồng là **X13 (rank 595, Grade 0/0)** và **X39 (rank 186, Grade 4/4)**: lượt xem đầu gán **A** (cùng lần chụp), người xem độc lập gán **B** (cùng mắt nhưng khác lần chụp). **QĐ34 chốt phân loại cuối B cho cả hai**, theo checklist A.3 và dấu hiệu khung ảnh/khấc máy lệch.

Theo Phụ lục A.5, trường hợp **A → B không làm thay đổi S0, `splits.json`, các mặt nạ hoặc metric**: ảnh trong từng cặp vốn đã nằm cùng phân hoạch ở cả 5 fold. Báo cáo vẫn phải giữ **mức đồng thuận trước khi thống nhất** và nêu giới hạn của quy trình kiểm tra chéo.

| File hồ sơ | Vai trò |
|---|---|
| [`crosscheck_sample_v1.csv`](../../../data/aptos/data_quality/crosscheck_sample_v1.csv) | Danh sách 65 cặp được lấy mẫu mù |
| [`near_duplicate_crosscheck_v1.csv`](../../../data/aptos/data_quality/near_duplicate_crosscheck_v1.csv) | Phiếu đánh giá độc lập; **phải giữ đúng bản gốc** (đối chiếu SHA-256, không đổi định dạng `review_date`) |
| [`crosscheck_agreement_v1.json`](../../../data/aptos/data_quality/crosscheck_agreement_v1.json) | Kết quả phân tích mức đồng thuận |
| [`crosscheck_reconciliation_v1.csv`](../../../data/aptos/data_quality/crosscheck_reconciliation_v1.csv) | **Đã commit**: biên bản chốt X13/X39 là B, gồm `blind_id, pair_id, rank, first, second, final_classification, reason, decided_by, date` |
| [`analyze_crosscheck.py`](../../../scripts/analysis/analyze_crosscheck.py) | Script tính độ đồng thuận từ phiếu đánh giá |

**Không sửa `near_duplicate_review_v1.csv` đã khóa**; N43 yêu cầu commit hồ sơ và cập nhật các dòng QĐ30–QĐ35, N35–N43 trong `Reviewer-Comments.xlsx`. Trạng thái N37/N43 chỉ được ghi **Done** sau khi push thành công và kiểm tra link Evidence có thể mở được.

## 12. Checklist đồng bộ N37 + N43

- [x] Notebook MVP seed 42, N40 và GĐ2 có đường dẫn GitHub đã xác minh; lịch sử notebook cũ vẫn tra được qua Git.
- [x] Output N40 đã push: `3b66a5e`.
- [x] Output GĐ2 đã push: `20e2db5`.
- [x] Output Final Benchmark đã push: `aebb9d5`.
- [x] Biên bản reconciliation và kết quả agreement đã commit.
- [x] Bản notebook phân tích cuối trong repository (Kaggle đã chạy thành công).
- [ ] Kiểm tra bản gốc `near_duplicate_crosscheck_v1.csv` theo SHA-256 và đồng bộ hồ sơ S0 trên Drive; không sửa CSV đã khóa.
- [ ] Nội dung Docs Chương 6 đã đồng bộ N41/QĐ35/QĐ36; còn xác minh/cập nhật PDF hoặc Markdown lưu trong repo nếu cần.
- [ ] Sau khi push README này, kiểm tra link minh chứng và cập nhật Reviewer-Comments; không tự đánh dấu Done toàn bộ N37/N43 khi còn mục chưa xác minh.

Các mốc trạng thái ngày 28/11 là lịch sử. Đánh giá hiện tại căn cứ manifest/commit và báo cáo mới, không suy luận từ tên notebook.

## 13. Quy ước cập nhật kết quả trong tương lai

- README này bao phủ **quy trình hiện tại lẫn toàn bộ lộ trình đã phê duyệt**, bao gồm notebook `SEED_EVAL` riêng của MVP, 9 baseline GĐ2, `CPU_TEST`, preflight, tuning, khóa lựa chọn, OOF 19×3, kiểm định thống kê và báo cáo. Người tiếp tục dự án có thể dùng ngay mà không phải tự ghép các bước từ nhiều lần Review.
- **Không đánh dấu việc đã hoàn tất chỉ vì README đã mô tả.** Trạng thái thực tế được xác định bằng `git log`, notebook đã chạy, log, `cpu_tests.json`, `preflight.json`, selection lock, OOF, manifest và bản ghi `Reviewer-Comments.xlsx`.
- Khi có phiên thực nghiệm hoặc phân tích mới, ưu tiên **thêm minh chứng và commit thực thi**; không cần sửa lại phần hướng dẫn cố định bên trên, trừ khi giao thức thay đổi so với QĐ31–QĐ35.
- Các file checkpoint `.pt` và dự đoán `.npz` có thể lưu thêm trong repository nếu thỏa giới hạn GitHub và được quản lý dung lượng phù hợp (Git LFS khi cần); **không xóa bản sao lưu kết quả trên Drive**.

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

