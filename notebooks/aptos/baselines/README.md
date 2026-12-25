# APTOS 2019 — Benchmark 19 phương pháp cho phân độ bệnh võng mạc đái tháo đường

## N37 · Truy vết APTOS — 26/12/2026

| Phạm vi | Mã hiện hành | Commit nguồn / khóa | Kết quả | Commit lưu kết quả ban đầu |
|---|---|---|---|---|
| MVP · 42 | [Notebook](./FullTrainAptosGD1/OneSeed/aptos_mvp.ipynb) | [b2875b9](https://github.com/datachain-uit/CN-24520336-DungHD/commit/b2875b9d59b3566c404d93c35b680c264fbb3719) khóa lựa chọn | [Summary](./FullTrainAptosGD1/OneSeed/FullTrain/summary.csv) | [91711b9](https://github.com/datachain-uit/CN-24520336-DungHD/commit/91711b9636827152770a9862241249d43232fc1d) |
| N40 · 43–44 | [Notebook](./FullTrainAptosGD1/TwoSeedRemained/aptos_mvp_N40_seed_eval_t4x2.ipynb) | [c57cca7](https://github.com/datachain-uit/CN-24520336-DungHD/commit/c57cca768dff5b935bbb11f6544c2eb816c129dd) | [Manifest](./FullTrainAptosGD1/TwoSeedRemained/N40_EVAL/aptos_mvp_n40/N40_manifest.json) | [3b66a5e](https://github.com/datachain-uit/CN-24520336-DungHD/commit/3b66a5ed2631cca0bed3a813a8532408ab484fbe) |
| GĐ2 · 9 baseline | [Notebook](./FullTrainAptosGD2/aptos_gd2_9baselines.ipynb) | [0235697](https://github.com/datachain-uit/CN-24520336-DungHD/commit/0235697e6fa8c89afb799a2925bba28279eb1b7f) / [8699958](https://github.com/datachain-uit/CN-24520336-DungHD/commit/8699958d943a517805d0afe78e26ae09e98734fa) | [Manifest](./FullTrainAptosGD2/GD2_EVAL/aptos_gd2/GD2_EVAL_manifest.json) | [20e2db5](https://github.com/datachain-uit/CN-24520336-DungHD/commit/20e2db5adcc1ef15343b7befb8ad6b7909d8b105) |
| CORAL v2 | [Notebook](./CoralV2/aptos_coral_v2.ipynb) | [1deab14](https://github.com/datachain-uit/CN-24520336-DungHD/commit/1deab14d1d129e00e1209af5312b9065e1e22540) / [0b33c3d](https://github.com/datachain-uit/CN-24520336-DungHD/commit/0b33c3dbe9e374f96429cbb1e134b9dab0604a05) | [Manifest](./CoralV2/EVAL/aptos_coral_v2/CORAL_V2_EVAL_manifest.json) | [da6394d](https://github.com/datachain-uit/CN-24520336-DungHD/commit/da6394dd172dea80325db80ed8d0b9a41c69c41b) |
| Final Benchmark V2 | [Notebook](./APTOS_FINAL_BENCHMARK_NEW/APTOS_FINAL_BENCHMARK_V2/Code/aptos_final_benchmark_v2.ipynb) | analysis_commit = null | [Manifest](./APTOS_FINAL_BENCHMARK_NEW/APTOS_FINAL_BENCHMARK_V2/analysis_manifest.json) | [8ab2040](https://github.com/datachain-uit/CN-24520336-DungHD/commit/8ab2040320b9e2ebbb18b09eac9d953942b9b3a9) |
| H5 Device Probe | [Notebook](./APTOS_DEVICE_PROBE/aptos-h5-device-probe-2.ipynb) | Notebook lưu sau output [2a605ed](https://github.com/datachain-uit/CN-24520336-DungHD/commit/2a605ed186d2d0ad554c9dcc10ce93fb76638ad2) | [Manifest](./APTOS_DEVICE_PROBE/h5_manifest.json) | [61cbaa8](https://github.com/datachain-uit/CN-24520336-DungHD/commit/61cbaa8137e1db77bcde4a629e8c7c1c785493af) |

Các liên kết tệp theo cấu trúc hiện hành. Các commit lưu kết quả có thể dùng đường dẫn cũ. MVP được lưu dưới tên code-fixed-4 sau khi chạy. Khóa lựa chọn không chứng minh SHA của notebook thực thi. N40, GĐ2 và CORAL v2 đều có code_commit trong manifest. GĐ2 hoãn phần thống kê để tổng hợp ở V2. CORAL v2 thay v1 trong bảng chính.

V2 có original_analysis_blob nhưng thiếu analysis_commit. H5 ghi nguồn checkpoint MVP và mốc kiểm tra metadata, chưa xác minh SHA notebook trước run. Không dùng commit lưu kết quả thay SHA thực thi. Các trạng thái kế hoạch ngày 28/11 bên dưới chỉ mô tả lịch sử.

**Notebook MVP (GĐ1, đã có FULL_TRAIN seed 42):** [`aptos_mvp.ipynb`](./FullTrainAptosGD1/OneSeed/aptos_mvp.ipynb)

**Notebook 9 baseline GĐ2 (đã hoàn tất đánh giá):** [`aptos_gd2_9baselines.ipynb`](./FullTrainAptosGD2/aptos_gd2_9baselines.ipynb)

**Giao thức GĐ2:** [Kịch bản thực nghiệm APTOS 2019 — Chương 6](https://docs.google.com/document/d/10dDtXXlwZxqU4C-ggS37hYcyEYphIrCSmVReYypjBK8/edit)

**Mã kiểm thử:** [`test_aptos_mvp.py`](../../../test/test_aptos_mvp.py), [`test_aptos_mvp_disk_cache_fixed.py`](../../../test/test_aptos_mvp_disk_cache_fixed.py), [`test_amp_overflow.py`](../../../test/test_amp_overflow.py)

**Giao thức dữ liệu S0:** [`data/aptos/README.md`](../../../data/aptos/README.md)

**Phiên thực nghiệm tham chiếu:** [Kaggle — code-fixed-4, scriptVersionId 372426098](https://www.kaggle.com/code/xiayu05/code-fixed-4/output?scriptVersionId=372426098)

**Thư mục lưu trữ kết quả:** [Google Drive — FullTrain](https://drive.google.com/drive/folders/11UIZwlqMOsauhlT5Y0aJwQWa9m8g1ooI) (kiểm tra sự hiện diện và tính toàn vẹn của các artifact trước khi sử dụng).

**Định hướng tài liệu:** README mô tả **cả quy trình đã thực hiện lẫn quy trình chính thức dự kiến sau khi hoàn tất N39–N42**. Các phần "theo thiết kế", "sẽ thực hiện" là hướng dẫn cho tương lai, **không phải bằng chứng rằng code đã hỗ trợ hoặc thí nghiệm đã hoàn thành**. Trạng thái ngày 28/11/2026 được giữ làm mốc kiểm toán; khi chạy xong, tra cứu artifact, log, commit và bảng kết quả thay vì sửa các hướng dẫn kỹ thuật ổn định bên dưới.

## Cập nhật kết quả 12/12/2026 — H5/N1 (QĐ10)

Các trạng thái 28/11 trong tài liệu là mốc lịch sử. Benchmark 19 phương pháp × 3 seed đã có kết quả; CORAL v2 thay v1 trong bảng chính, N46/N47 đã thực hiện bootstrap ảnh/cụm B=10.000 và Holm. [Final Benchmark V2](./APTOS_FINAL_BENCHMARK_NEW/APTOS_FINAL_BENCHMARK_V2/analysis_manifest.json); [bản cũ](./APTOS_FINAL_BENCHMARK_OLD/).

### Device probe (Review-2026-11-22 §6.4)

Giữ S0-v1.0 (3.583 ảnh, 5 fold, seed 42). Dùng 15 best.pt A0/A8/SLACE và ResNet50 ImageNet V2 chưa fine-tune; freeze encoder, trích đặc trưng GAP 2.048 chiều, tiền xử lý deterministic không augmentation. Nhãn probe là nhóm kích thước ảnh gốc (proxy thu nhận, không phải ID camera). Gộp nhóm dưới 50 ảnh trên S0 vào Other; mapping cố định. Tách riêng All, Grade 0 và Grade 2. Fit StandardScaler trên Train, multinomial logistic L2/LBFGS, chọn C trên Validation BA từ {0.001, 0.01, 0.1, 1, 10, 100}, hòa chọn C nhỏ hơn, không refit; Test chỉ dùng đánh giá.

| Encoder | All (%, mean ± SD) | Grade 0 | Grade 2 |
|---|---:|---:|---:|
| A0 | 79.93 ± 4.12 | 78.92 ± 2.73 | 72.05 ± 6.20 |
| A8 | 80.75 ± 3.01 | 81.51 ± 6.35 | 73.21 ± 3.40 |
| SLACE | 79.78 ± 3.58 | 81.30 ± 4.33 | 74.87 ± 4.06 |
| ImageNet | 94.52 ± 1.73 | 78.87 ± 5.85 | 85.79 ± 5.81 |
| Random expected | 9.09 | 14.29 | 10.00 |

BA mean ± sample SD qua 5 fold. Random kỳ vọng 1/K, K=11/7/10. Manifest COMPLETED: 12 self-tests, 100 audit checks cuối phiên, 15 checkpoint hash, 16 feature matrices, 60 probe evaluations. Kaggle T4×2, AMP, batch 64, wall 3825 s, feature extraction 242.27 s. `code_commit=null`; commit lưu output không phải commit nguồn lúc chạy. Không train lại CNN. Output đã lưu ở commit `61cbaa8`.

- [Commit output 61cbaa8](https://github.com/datachain-uit/CN-24520336-DungHD/commit/61cbaa8137e1db77bcde4a629e8c7c1c785493af)
- [Manifest](./APTOS_DEVICE_PROBE/h5_manifest.json), [Summary](./APTOS_DEVICE_PROBE/probe_summary.csv), [Fold metrics](./APTOS_DEVICE_PROBE/probe_fold_metrics.csv), [Group mapping](./APTOS_DEVICE_PROBE/group_mapping.csv), [Audit](./APTOS_DEVICE_PROBE/s0_checkpoint_audit.json)
- [Result – H5 Device Probe](https://docs.google.com/spreadsheets/d/1ONxVLJqxr9CAly14M0c-7hkaalUjHkYY2Op8odK0lgY/edit#gid=17122026)
- [Reviewer-Comments – N1](https://docs.google.com/spreadsheets/d/1DUYTghOePEYhtfl55Q0HjypVE_Y1exT55aiOK7kqauw/edit#gid=1560904018)

**Tái lập:** [Notebook H5](./APTOS_DEVICE_PROBE/aptos-h5-device-probe-2.ipynb) lưu tại 2a605ed sau output 61cbaa8. Gắn APTOS, S0, nguồn checkpoint MVP và ImageNet weights đúng hash trước khi chạy lại.

**Diễn giải:** thông tin nhóm thu nhận giải mã được từ đặc trưng ngay khi cố định Grade; ImageNet cũng chứa thông tin đó. A8 chưa chứng minh giảm khả năng giải mã so với A0/SLACE. Probe không chứng minh mô hình dùng thông tin thu nhận để dự đoán Grade, không suy luận nhân quả hoặc xác định camera thực. H5 tổng thể cần tổng hợp P/M và độ bất định; DDR chưa chạy.

## 1. Tổng quan

Repository triển khai **benchmark có kiểm soát 19 phương pháp/hàm loss** cho bài toán phân độ bệnh võng mạc đái tháo đường (DR) thành **5 mức (0–4)** trên APTOS 2019. Giữ cố định backbone, tiền xử lý, phân hoạch S0 và giao thức đánh giá để tập trung so sánh cơ chế của các loss.

| Giai đoạn | Phương pháp | Trạng thái được xác nhận đến 28/11/2026 |
|---|---|---|
| **GĐ1 — MVP** | 10 phương pháp: `A0`, `A3`, `A4`, `A6`, `A8`, `A9`, `A11`, `A12`, `SLACE`, `CORN` | Đã hoàn thành `FULL_TRAIN` **seed 42 × 5 fold**, có checkpoint, OOF và output để kiểm tra lại |
| **GĐ2** | 9 baseline bổ sung (xem Mục 8) | Đã viết notebook và giao thức Chương 6; **chưa chạy `CPU_TEST` và chưa huấn luyện GPU** tại thời điểm đánh giá |

**Đích thực nghiệm cuối cùng:** 10 phương pháp MVP + 9 baseline bổ sung = **19 phương pháp**, mỗi phương pháp có **3 seed (42, 43, 44)** và **5 fold**; kết quả được tổng hợp từ OOF, kiểm định ghép cặp và hiệu chỉnh đa kiểm định. README trình bày sẵn toàn bộ lộ trình để người chạy không cần thay đổi mô tả giao thức mỗi lần bổ sung một seed hay một đợt kết quả.

GĐ1 tạo **50 kết quả phương pháp × fold** trên **S0-v1.0**; mỗi ảnh hợp lệ xuất hiện trong Test đúng một lần khi ghép OOF. Việc chọn BatchNorm và tuning/khóa siêu tham số chỉ dùng **Train/Validation fold 0**; Test không tham gia lựa chọn. GĐ2 được thiết kế để hoàn thiện so sánh **19 phương pháp × 3 seed (42, 43, 44)**; đây là **mục tiêu**, không phải kết quả đã chạy xong.

**Notebook chính thức:** `aptos_mvp.ipynb` thay thế tên `code-fixed-4.ipynb` cho quy trình MVP; `aptos_gd2_9baselines.ipynb` là notebook mới, độc lập, **không chỉnh sửa hay ghi đè MVP**. Theo N37, chỉ giữ hai notebook này làm bản làm việc chính trong HEAD sau khi dọn các notebook cũ; lịch sử phiên bản cũ vẫn truy xuất qua Git.

Các thiết lập `RESUME_ROOT`, `FULL_TRAIN_STAGE`, `SELECTION_LOCK_COMMIT` và `GIT_COMMIT` trong CONFIG của MVP phản ánh một phiên thực thi cụ thể; cần xem xét lại trước khi khởi chạy thực nghiệm mới.

## 2. Môi trường và siêu tham số của MVP (seed 42)

Cấu hình dưới đây được lấy từ `FullTrain/config.txt` của phiên FULL_TRAIN đã hoàn thành, **không chỉ từ giá trị mặc định lúc khởi tạo CONFIG**.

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
| `SEED_EVAL` **(N40 — dự kiến bổ sung)** | Dùng siêu tham số đã khóa của MVP, chạy **seed 43 hoặc 44** trên đủ 5 fold, **không tuning lại** | Output riêng từng seed, `config.seed` tương ứng, checkpoint và OOF NPZ để GĐ2 import |

`FULL_TRAIN` có hai giai đoạn:

1. **`TUNING_ONLY`:** chỉ sử dụng Train/Validation fold 0; tạo `bn_selection.json` và `selection_lock.json`, sau đó dừng để khóa và lưu dấu vết lựa chọn trước Test.
2. **`MVP_AFTER_LOCK`:** xác minh selection lock đã được commit trước khi đánh giá Test; khôi phục output tuning phù hợp qua `RESUME_ROOT`, tái sử dụng checkpoint đã chọn ở fold 0, chạy các fold còn lại và tổng hợp OOF.

### Quy trình dự kiến cho seed 43 và 44 — `SEED_EVAL` (N40)

Đây là **giao thức cần triển khai vào `aptos_mvp.ipynb`**, không phải lời khẳng định notebook hiện đã có `SEED_EVAL`:

1. Chọn `MODE = "SEED_EVAL"`, `seed = 43` hoặc `44` và **thư mục output riêng** cho từng seed. Giữ nguyên nguồn APTOS, S0, tiền xử lý, backbone và điều kiện huấn luyện đã khóa.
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

| Mốc / phiên bản | Ý nghĩa | Commit hoặc minh chứng |
|---|---|---|
| **MVP — khóa lựa chọn** | Source tuning và `selection_lock.json` được khóa trước khi đánh giá Test | [Commit `b2875b9`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/b2875b9d59b3566c404d93c35b680c264fbb3719) |
| **MVP — chạy FULL_TRAIN** | Phiên `code-fixed-4.ipynb`, giai đoạn `MVP_AFTER_LOCK` | [Kaggle scriptVersionId `372426098`](https://www.kaggle.com/code/xiayu05/code-fixed-4/output?scriptVersionId=372426098) |
| **MVP — lưu output** | Commit tạo **sau** phiên chạy, có notebook và bản xuất kết quả; không đồng nhất với commit nguồn thực thi | [Commit `91711b9`](https://github.com/datachain-uit/CN-24520336-DungHD/commit/91711b9636827152770a9862241249d43232fc1d) |
| **MVP — notebook chuẩn hóa** | **`code-fixed-4.ipynb` → `aptos_mvp.ipynb`**; theo Review 28/11, bản trên Drive trùng từng byte với `code-fixed-4.ipynb` | [`aptos_mvp.ipynb`](./FullTrainAptosGD1/OneSeed/aptos_mvp.ipynb); commit chính thức của lần đồng bộ N37 cần xác nhận **sau khi push** |
| **GĐ2 — bản viết ngày 28/11** | Notebook mới `aptos_gd2_9baselines.ipynb`, 9 baseline, thiết kế 5 fold × 3 seed; **chưa thực nghiệm** | [`aptos_gd2_9baselines.ipynb`](./FullTrainAptosGD2/aptos_gd2_9baselines.ipynb); commit chính thức cần xác nhận **sau khi push** |
| **MVP — seed 43/44 (kế hoạch N40)** | Chạy `SEED_EVAL` sau khi code và selection lock được kiểm thử; đủ 5 fold cho mỗi seed | Commit code, log MOCK, output `config.seed = 43/44`, OOF; **chỉ ghi SHA sau khi thực hiện** |
| **GĐ2 — tuning/eval/3-seed (kế hoạch QĐ31/QĐ35)** | CPU_TEST → preflight → tuning fold 0 seed 42 → khóa lựa chọn → eval các fold/seed → tổng hợp 19 phương pháp | `cpu_tests.json`, `preflight.json`, `selection_lock_gd2.json`, OOF và phân tích; **chưa xem là đã có trước khi xuất hiện artifact** |

Các cell logic huấn luyện của phiên `code-fixed-4` tương ứng với nguồn tại thời điểm khóa lựa chọn; khác biệt chính nằm ở bốn giá trị cấu hình: `FULL_TRAIN_STAGE`, `SELECTION_LOCK_COMMIT`, `RESUME_ROOT`, `GIT_COMMIT`. Mã commit ghi trong `config.json` là **tham chiếu mã nguồn của phiên thực nghiệm**, không đồng nghĩa với commit lưu output sau khi chạy. Các notebook cũ vẫn có thể được tra cứu qua lịch sử Git.

Để lưu trữ lâu dài, giữ nguyên các đường dẫn nội bộ trong `FULL_TRAIN/` và sao lưu **`checkpoints/`, `predictions/`, các file JSON, CSV, log** ra ngoài Kaggle. Nên tạo manifest SHA-256 và kiểm tra lại checksum sau khi tải lên môi trường lưu trữ. Các file `.txt` kết quả tổng hợp trên GitHub không thay thế cho checkpoint `.pt` hoặc dự đoán thô `.npz`.


### Quy ước notebook trong HEAD (N37)

- **Giữ lại trong HEAD:** `aptos_mvp.ipynb` và `aptos_gd2_9baselines.ipynb`.
- **Bỏ bốn notebook tiền nhiệm khỏi HEAD** sau khi đối chiếu đúng tên bằng `git ls-files 'notebooks/aptos/baselines/*.ipynb'`. Không xóa lịch sử Git; không coi thao tác này là thay đổi thuật toán hay kết quả đã chạy.
- README phải trỏ tới **đường dẫn GitHub thực sự tồn tại sau khi push**. Cập nhật `Reviewer-Comments.xlsx` (N37) với các link Evidence đã mở kiểm tra; chỉ chuyển trạng thái **Done** khi hoàn thành.
- Không gán SHA của commit `91711b9` hoặc `b2875b9` thành commit cho notebook GĐ2: notebook GĐ2 được viết sau các commit đó. Khi thực hiện commit đồng bộ, bổ sung SHA thực tế vào nhật ký/Reviewer-Comments.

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

| # | Baseline GĐ2 | Trạng thái trong báo cáo 28/11/2026 |
|---:|---|---|
| 1 | CE + Oversampling | Đã đánh giá trong GĐ2 |
| 2 | Focal Loss | Đã đánh giá trong GĐ2 |
| 3 | Logit Adjustment | Đã đánh giá trong GĐ2 |
| 4 | NULS | Đã đánh giá trong GĐ2 |
| 5 | SORD | Đã đánh giá trong GĐ2 |
| 6 | CE-CS | Đã đánh giá trong GĐ2 |
| 7 | CORAL | Đã đánh giá, dùng CORAL v2 cho bảng chính |
| 8 | CDW-CE / OLL | Đã đánh giá trong GĐ2 |
| 9 | Mean-Variance Loss | Đã đánh giá trong GĐ2 |

GĐ2 kế thừa S0 và giao thức huấn luyện/đánh giá của MVP, nhưng có pipeline riêng cho 9 baseline. Tuning chỉ thực hiện trên Validation fold 0, seed 42, sau đó khóa `selection_lock_gd2.json` trước khi chạy các fold còn lại. Phân tích cuối cùng yêu cầu OOF của **19 phương pháp × 3 seed**, trong đó seed 43/44 của 10 phương pháp MVP cần chế độ `SEED_EVAL` riêng (N40).

**Trạng thái tại thời điểm đánh giá 28/11/2026:** notebook đã được đọc và kiểm tra về logic, nhưng **chưa có output chạy thực tế và chưa có `cpu_tests.json`**; không dùng các nhận xét mã nguồn thay cho minh chứng test PASS.

**Chốt trước khi thực nghiệm (QĐ35):** tinh chỉnh trên **fold 0, seed 42**, tối đa các trial trong lưới đã đăng ký của Chương 6, chỉ dùng validation để chọn. Với lưới đa chiều, nếu cần mở biên đúng quy tắc MVP: **SORD mở theo `s`**, **Mean-Variance mở theo `lambda1`** (×3 hoặc ÷3, tối đa một trial mở biên cho mỗi trường hợp được phép). **SLACE** là đối chứng mạnh nhất được chỉ định cố định cho họ so sánh thứ hai. Không bổ sung phương pháp mới ngoài 19 phương pháp khi chưa có quyết định thay đổi giao thức.

### Điều kiện bắt buộc trước tuning GĐ2

- [ ] **N41:** đổi CORAL sang tổng BCE trên 4 ngưỡng theo bài gốc; xử lý tính xác suất ordinal mà không dừng cả run vì ngưỡng chéo; bổ sung kiểm thử đối chiếu.
- [ ] **N42:** tách `training_code.sha256` (huấn luyện) khỏi hash toàn bộ code phân tích, tránh làm vô hiệu selection lock chỉ vì sửa code thống kê.
- [ ] **QĐ35:** cập nhật `BOUNDARY_AXES = {"SORD": "s", "MEAN_VARIANCE": "lambda1"}` trong CONFIG và Chương 6.
- [ ] **N39:** chạy `MODE = CPU_TEST` trên Kaggle có gắn **APTOS và S0 thật**; yêu cầu `cpu_tests.json` **0 FAIL, 0 SKIP**; lưu log và commit minh chứng.
- [ ] Commit code/giao thức/test đã kiểm chứng; gán `CODE_COMMIT` bằng SHA đầy đủ 40 ký tự. Sau khi khóa, không sửa các phần huấn luyện đã được hash nếu không lập phiên tuning mới.
- [ ] Chạy `GPU_PREFLIGHT`, lưu `preflight.json` đo một GPU và hai GPU; nếu tốc độ tăng dưới **1,3×** thì dùng một GPU.
- [ ] Commit `selection_lock_gd2.json` trước run đầu tiên ở fold 1; ghi `SELECTION_LOCK_COMMIT` đúng commit đã khóa.

**Kế hoạch tài nguyên (không phải kết quả đã chạy):** GĐ2 có thể dùng hai GPU T4 cho **hai tiến trình độc lập**, mỗi tiến trình dùng một GPU, batch 32; không mặc định sử dụng `DataParallel`. Ước lượng theo Review: khoảng **82 GPU-giờ T4** cho phần còn lại. Mốc M1 **06/12/2026**, M2 **03/01/2027** (QĐ33).

## 9. Quy trình thực nghiệm hoàn chỉnh cho tương lai (QĐ31, QĐ33–QĐ35)

Phần này là **quy trình mục tiêu end-to-end** cho người tiếp tục dự án, bao gồm những bước chưa triển khai hoặc chưa chạy ở mốc 28/11/2026. Không tự coi việc mô tả ở README là đã chạy thành công; đối chiếu mỗi giai đoạn với artifact và commit thực tế.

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
| [`near_duplicate_crosscheck_v1.csv`](../../../data/aptos/data_quality/near_duplicate_crosscheck_v1.csv) | QĐ42 chấp nhận bản GitHub. Giữ nguyên tệp, xem [đối chiếu SHA-256](../../../data/aptos/data_quality/README.md). |
| [`crosscheck_agreement_v1.json`](../../../data/aptos/data_quality/crosscheck_agreement_v1.json) | Kết quả phân tích mức đồng thuận |
| [`crosscheck_reconciliation_v1.csv`](../../../data/aptos/data_quality/crosscheck_reconciliation_v1.csv) | Biên bản chốt X13/X39 là B, gồm `blind_id, pair_id, rank, first, second, final_classification, reason, decided_by, date` |
| `analyze_crosscheck.py` (chưa xác minh vị trí) | [Kết quả đồng thuận đã lưu](../../../data/aptos/data_quality/crosscheck_agreement_v1.json) |

Giữ nguyên nhật ký và CSV đã khóa. Theo QĐ42 (19/12/2026), 65/65 dòng khớp nội dung ngoài định dạng ngày và ký tự xuống dòng. Mức đồng thuận hai người đánh giá là 63/65 cặp. Xem [hồ sơ N43](../../../data/aptos/data_quality/README.md).

## 12. Checklist lịch sử N37 và cập nhật N43 theo QĐ42

- [ ] Trên `main`/HEAD chỉ còn hai notebook làm việc chính: `aptos_mvp.ipynb` và `aptos_gd2_9baselines.ipynb`; notebook cũ vẫn tra được từ lịch sử Git.
- [ ] README đã phản ánh đúng nguồn gốc phiên `code-fixed-4 → aptos_mvp`, commit mốc lịch sử, kết quả GĐ2 và vị trí output FULL_TRAIN.
- [ ] Có Chương 6 dưới dạng PDF hoặc Markdown trong commit và link tham chiếu tới bản Google Docs.
- [x] N43 — Cô chấp nhận CSV GitHub theo QĐ42. X13 và X39 đã thống nhất thành B theo QĐ34.
- [ ] Sau khi push, kiểm tra liên kết README kiểm tra chéo và cập nhật bằng chứng trong Reviewer-Comments để đóng N43.
- [ ] Push thành công; mở kiểm tra toàn bộ các link GitHub trong README và `Reviewer-Comments.xlsx` trước khi đánh dấu **Done**.

> **Quy tắc phiên bản:** ghi rõ code đã **viết**, đã **kiểm thử**, hay đã **chạy GPU**; không đồng nhất ba trạng thái này. Kết quả GĐ1 và bằng chứng FULL_TRAIN seed 42 không tự động xác nhận tính đúng đắn hoặc hiệu quả của các baseline GĐ2.

## 13. Quy ước cập nhật kết quả trong tương lai

- README này bao phủ **quy trình hiện tại lẫn toàn bộ lộ trình đã phê duyệt**, bao gồm `SEED_EVAL` của MVP, 9 baseline GĐ2, `CPU_TEST`, preflight, tuning, khóa lựa chọn, OOF 19×3, kiểm định thống kê và báo cáo. Người tiếp tục dự án có thể dùng ngay mà không phải tự ghép các bước từ nhiều lần Review.
- **Không đánh dấu việc đã hoàn tất chỉ vì README đã mô tả.** Trạng thái thực tế được xác định bằng `git log`, notebook đã chạy, log, `cpu_tests.json`, `preflight.json`, selection lock, OOF, manifest và bản ghi `Reviewer-Comments.xlsx`.
- Sau khi bổ sung code N40/N41/N42 hoặc chạy seed 43/44, ưu tiên **thêm minh chứng và commit thực thi**; không cần sửa lại phần hướng dẫn cố định bên trên, trừ khi giao thức thay đổi so với QĐ31–QĐ35.
- Các file checkpoint `.pt` và dự đoán `.npz` có thể lưu thêm trong repository nếu thỏa giới hạn GitHub và được quản lý dung lượng phù hợp (Git LFS khi cần); **không xóa bản sao lưu kết quả trên Drive**.
