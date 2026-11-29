# Chạy baseline B0–B5 trên Kaggle

Cả nhóm chạy cùng một notebook, cùng version thư viện (`requirements.txt`) và cùng commit, nên kết quả so được với nhau.

| File | Nội dung |
|---|---|
| `run_baselines_kaggle.ipynb` | Notebook chạy B0–B5 + b1t, rồi kiểm kết quả theo evaluation framework |
| `requirements.txt` | Version cố định của numpy, pandas, scikit-learn, scipy, xgboost, pyyaml, matplotlib |

## Các bước

1. **Tạo notebook:** kaggle.com → **Create → New Notebook → File → Import Notebook**, chọn `kaggle/run_baselines_kaggle.ipynb`.
2. **Settings** (panel bên phải):
   - Internet: **On**
   - Accelerator: **None**. B5 LSTM phải chạy CPU mới tái lập được; notebook cũng tự ép CPU.
   - Persistence: **Files only**
3. **Sửa ô thông số đầu tiên:** `BRANCH` (branch cần chạy) và `MODELS` nếu chỉ muốn chạy vài mô hình.
4. **Chạy thử:** để `SMOKE = True`, bấm **Run All**. Mỗi mô hình chỉ chạy 1/10 số fold. Ở bước kiểm, FAIL ở mục "giai đoạn test" là bình thường khi chạy thử.
5. **Chạy thật:** đặt `SMOKE = False`, bấm **Save Version → Save & Run All (Commit)**. Kaggle chạy nền, tối đa 12 giờ, tắt trình duyệt cũng không sao.
6. **Lấy kết quả:** mở version vừa chạy, vào tab **Output**, tải `results_kaggle.zip`.

## Trong `results_kaggle.zip`

| Đường dẫn | Nội dung |
|---|---|
| `versions.txt` | Python, version các thư viện, số CPU, commit đã chạy |
| `env_pip_freeze.txt` | Toàn bộ thư viện của môi trường |
| `predictions/{mã}_{config}.csv` | Dự báo, cùng định dạng với `pipeline/results/predictions/` |
| `tables/` | Bảng E1: Δ, theo năm, so với luật đảo chiều |
| `framework_check/checks.csv` | Kết quả kiểm theo evaluation framework (PASS / WARN / FAIL) |
| `b1t/` | Output của `b1t_tuning.py` |

## Quy ước

- Đổi version trong `requirements.txt` thì **cả nhóm chạy lại**, vì B4 (xgboost) và B5 (torch) cho kết quả khác giữa các version.
- Khi báo cáo một số liệu, ghi kèm commit trong `versions.txt`.
- Torch dùng bản có sẵn của Kaggle. Version thực tế ghi trong `versions.txt`.
