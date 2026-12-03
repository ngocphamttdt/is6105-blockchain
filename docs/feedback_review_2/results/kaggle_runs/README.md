# Output 12 kernel Kaggle (góp ý lần 2)

Mỗi baseline chạy hai lần trên Kaggle: bỏ Flows (`NO_FLOWS = True`, 27 On-chain) và có Flows (33 On-chain).
Thư mục `<baseline>-<noflows | flows>/` là output của một kernel, tải về bằng `kaggle kernels output`.

| Kernel | Mô hình | Commit code |
|---|---|---|
| `b0b3-*` | b0maj, b0pers, b0rev, b3, b3t | `ef85272` |
| `b1-*` | b0rev, b1, b1fs, b1t | `ef85272` |
| `b2-*` | b0rev, b2, b2t | `ef85272` |
| `b4-*` | b0rev, b4, b4t | `81fee1f` |
| `b5-*` | b0rev, b5 | `81fee1f` |
| `b5t-*` | b0rev, b5t | `81fee1f` (+ vá `framework.yaml`, sau đó là PR #24) |

Commit chính xác của từng kernel ghi trong `versions.txt`. `ef85272` chỉ khác `81fee1f` ở một dòng của
`framework.yaml`, code mô hình giống hệt.

## Trong mỗi kernel

| Đường dẫn | Nội dung |
|---|---|
| `predictions/{mã}_{config}.csv` | Dự báo, cùng định dạng với `pipeline/results/predictions/` |
| `framework_check/` | Kết quả `check_framework.py` (PASS / WARN / FAIL) |
| `tuning/params/` | Tham số chọn ở mỗi lần tune (đọc bởi kiểm G2) |
| `log/` | Log tuning riêng của `b1t` và `b5t` |
| `logs/{mã}.txt`, `progress.csv` | Log và số phút chạy của từng mô hình |
| `tables/` | Bảng E1 do `run_all.py` tính |
| `versions.txt`, `env_pip_freeze.txt`, `feature_sets.json` | Môi trường, commit, bộ đặc trưng đã dùng |
| `kaggle/{kernel}.ipynb`, `kaggle/kernel-metadata.json` | Notebook và metadata đã đẩy lên Kaggle cho kernel này |
| `kaggle/notebook_output.log` | Toàn bộ stdout / stderr của notebook trên Kaggle (dựng môi trường, test, chạy, kiểm) |

## Ghi chú

- Notebook trong `kaggle/` là bản `kaggle/run_baselines_kaggle.ipynb` với ô thông số đã điền
  (`BASELINES`, `NO_FLOWS`). Các kernel B0–B3 dùng bản sửa cách chạy `b1t` trước khi đưa lên `main`;
  `main` (commit `1f3d117`) có cùng nội dung, viết gọn hơn.
- Kernel `b5t-*` có thêm một ô vá `framework.yaml` (thêm `lstm_tuned` vào `special_runners`), vì lúc chạy
  PR #24 chưa merge. `b5t-noflows/kaggle/v1_error/` là log lần chạy đầu bị dừng ở bước kiểm config vì thiếu dòng
  này; lần chạy đó không có kết quả mô hình.
- `framework_check/checks.csv` của hai kernel B2 đã được chạy lại bằng `check_framework.py` bản sửa
  (bỏ FAIL giả "max_samples = nan"). Mọi file khác giữ nguyên như tải từ Kaggle.
- Phân tích: `python docs/feedback_review_2/src/analyze_kaggle.py docs/feedback_review_2/results/kaggle_runs docs/feedback_review_2/results/kaggle .`
