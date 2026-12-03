# Chạy baseline B0–B5 trên Kaggle

Cả nhóm chạy cùng một notebook, cùng môi trường và cùng commit, nên kết quả so được với nhau.

**Môi trường chuẩn:** notebook không dùng Python và thư viện có sẵn của Kaggle. Nó dùng `uv` dựng một môi trường riêng giống hệt máy đã tạo ra kết quả hiện có: **Python 3.13.11**, **torch 2.7.1 bản CPU** và đúng các version trong `requirements.txt`. Sau đó `check_env.py` kiểm lại; lệch version nào là notebook dừng trước khi chạy mô hình.

| File | Nội dung |
|---|---|
| `run_baselines_kaggle.ipynb` | Notebook chạy B0–B5 + b1t, rồi kiểm kết quả theo evaluation framework |
| `requirements.txt` | Môi trường chuẩn: version Python (dòng `# python==`) và mọi thư viện, kể cả torch |
| `check_env.py` | Kiểm môi trường đang chạy có khớp `requirements.txt` không. Chạy được cả trên máy cá nhân: `python kaggle/check_env.py` |

## Các bước

1. **Tạo notebook:** kaggle.com → **Create → New Notebook → File → Import Notebook**, chọn `kaggle/run_baselines_kaggle.ipynb`.
2. **Settings** (panel bên phải):
   - Internet: **On**
   - Accelerator: **None**. B5 LSTM phải chạy CPU mới tái lập được; notebook cũng tự ép CPU.
   - Persistence: **Files only**
3. **Sửa ô thông số đầu tiên:** `BRANCH` và `BASELINES` (xem mục dưới).
4. **Chạy thử:** để `SMOKE = True`, bấm **Run All**. Mỗi mô hình chỉ chạy 1/10 số fold. Ở bước kiểm, FAIL ở mục "giai đoạn test" là bình thường khi chạy thử.
5. **Chạy thật:** đặt `SMOKE = False`, bấm **Save Version → Save & Run All (Commit)**. Kaggle chạy nền, tối đa 12 giờ, tắt trình duyệt cũng không sao.
6. **Lấy kết quả:** mở version vừa chạy, vào tab **Output**, tải `results_<baseline>.zip`.

## Mỗi người chạy baseline mình phụ trách

Trong ô thông số đầu tiên, đặt `BASELINES` là baseline của mình. Mọi người dùng **cùng `BRANCH`**.

| `BASELINES` | Notebook chạy |
|---|---|
| `["B1"]` | `b0rev`, `b1`, `b1fs`, `b1t` |
| `["B2"]` | `b0rev`, `b2`, `b2t` |
| `["B3"]` | `b0rev`, `b3`, `b3t` |
| `["B4"]` | `b0rev`, `b4`, `b4t` |
| `["B5"]` | `b0rev`, `b5` |

- Danh sách tự lấy theo trường `baseline:` trong `pipeline/configs/models/*.yaml`. Thêm config mới thì notebook tự chạy luôn.
- `b0rev` luôn được chạy kèm, vì đây là mốc bắt buộc để kiểm. Luật này chỉ mất vài giây.
- Muốn bỏ một mã thì thêm vào `EXCLUDE`, ví dụ `EXCLUDE = ["b4t"]`.
- `NO_FLOWS = True` thêm `--no-flows`: cấu hình `ohlcv_onchain` còn 27 On-chain (bỏ nhóm Flows), như phép so sánh chính `pipeline/results/no_flows/`. Mặc định `False` (33 On-chain, có Flows). Output khi đó là `results_<baseline>_noflows.zip`; không ghép kết quả có Flows và bỏ Flows chung một thư mục.
- Output là `results_B1.zip`, `results_B2.zip`, …

**Ghép kết quả của cả nhóm:**

1. Mở `versions.txt` trong từng zip: **commit và version thư viện phải giống nhau**.
2. Giải nén mọi zip, chép hết `predictions/*.csv` vào chung một thư mục, ví dụ `merged/predictions/`.
3. File `b0rev_*.csv` của mọi người phải giống hệt nhau. Nếu khác nhau thì môi trường đang không giống nhau.
4. Kiểm cả nhóm một lần:
   ```bash
   python pipeline/src/check_framework.py --results merged
   ```

## Trong `results_<baseline>.zip`

| Đường dẫn | Nội dung |
|---|---|
| `versions.txt` | Bảng kiểm môi trường (Python, từng thư viện), máy, số CPU, branch và commit đã chạy |
| `env_pip_freeze.txt` | Toàn bộ thư viện của môi trường |
| `predictions/{mã}_{config}.csv` | Dự báo, cùng định dạng với `pipeline/results/predictions/` |
| `tables/` | Bảng E1: Δ, theo năm, so với luật đảo chiều |
| `framework_check/checks.csv` | Kết quả kiểm theo evaluation framework (PASS / WARN / FAIL) |
| `logs/{mã}.txt`, `progress.csv` | Log và số phút chạy của từng mô hình |
| `log/b1t_{config}/` | Log chọn tham số của `b1t` (chạy bằng `rerun_e1.run_b1t`, cùng 10 OHLCV và cùng cách bỏ Flows như các mô hình khác) |

## Quy ước

- Đổi version trong `requirements.txt` thì **cả nhóm chạy lại**, vì B4 (xgboost) và B5 (torch) cho kết quả khác giữa các version.
- Khi báo cáo một số liệu, ghi kèm commit trong `versions.txt`.
- Chạy trên máy cá nhân thì chạy `python kaggle/check_env.py` trước. Phải ra "Môi trường khớp" thì kết quả mới so được với kết quả trên Kaggle.
- Kaggle dùng CPU x86_64, máy cá nhân có thể là ARM (Mac M-series). Cùng version nhưng khác kiến trúc CPU vẫn có thể làm số thực lệch ở chữ số rất nhỏ, nhất là B4 và B5. Vì vậy số liệu chính thức nên lấy từ Kaggle.
