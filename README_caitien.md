# G-DDPM: thực nghiệm lại và cải tiến (bản fork phục vụ học tập)

Bản fork từ kho mã của tác giả: https://github.com/AmirMiraki/GDDPM

Bài báo gốc: A. Miraki, P. Parviainen, R. Arghandeh, "Probabilistic forecasting of renewable energy and electricity demand using Graph-based Denoising Diffusion Probabilistic Model", Energy and AI 19 (2025) 100459.

## Các phiên bản

| Phiên bản | Nội dung |
|---|---|
| B0 | Mã nguồn của tác giả, chỉ đổi loại ô hồi quy LSTM thành GRU như bài báo |
| B1 | B0 + sửa nhánh tích chập đồ thị (mỗi nút là một biến, đồ thị riêng cho từng mẫu) và chiều embedding 5 như bài báo |
| B2 | B1 + cộng nhiễu vào các giá trị trễ thuộc phần dự báo khi huấn luyện (`--noise`) |
| B3 | B1 + cửa sổ lịch sử dài hơn (`--context`); mặc định 168 giờ cho tầm 72 giờ, 24 giờ cho các tầm khác |

Mặc định `run_exp.py` chạy B3. Khi tắt các thay đổi (`--version B0`), mã nguồn chạy giống hệt bản gốc của tác giả.

## Các tệp đã thay đổi so với bản gốc

- `Algorithm/epsilon_theta.py`: sửa nhánh tích chập đồ thị (tham số `fix_graph`).
- `Algorithm/GDDPM_network.py`: chiều embedding (`fix_embed`), nhiễu giá trị trễ (`lag_noise`).
- `Algorithm/GDDPM_estimator.py`: truyền các tham số trên vào mạng.
- `run_exp.py` (mới): chạy một thí nghiệm trên Use case 1 với cấu hình và cách đánh giá của demo tác giả.
- `driver.py` (mới): chạy nhiều seed song song trên Google Colab và tổng hợp kết quả.
- `run_xai.py` (mới): phân tích XAI trên B1 và B3, tầm 72 giờ: che đầu vào, thay giá trị trễ tự sinh bằng giá trị thật, đánh giá trên 14 cửa sổ.
- `chay_xai.py` (mới): chạy `run_xai.py` cho 5 seed song song trên Google Colab và in bảng tổng hợp. Cần `run_xai.py` đặt ở `/content`.

## Cách chạy

```bash
python run_exp.py --horizon 72 --seed 0                       # B3 (mặc định)
python run_exp.py --version B0 --horizon 72 --seed 0          # mã nguồn gốc + GRU
python run_exp.py --version B1 --horizon 72 --seed 0
python run_exp.py --version B2 --horizon 72 --seed 0 --noise 0.2
python run_exp.py --version B3 --horizon 72 --seed 0 --context 168
```

Thực nghiệm trong báo cáo dùng seed 0 đến 4, tầm dự báo 24, 48 và 72 giờ, Python 3.11, PyTorch 2.3.0, GluonTS 0.9.9, GPU NVIDIA L4.

## Kết quả chính (trung bình 5 seed, Use case 1)

| Tầm | Chỉ số | B0 | B1 | B2 | B3 (168 giờ) |
|---|---|---|---|---|---|
| 72 giờ | MAE | 594.31 | 590.33 | 570.44 | 383.85 |
| 72 giờ | CRPS | 0.1253 | 0.1211 | 0.1200 | 0.0750 |
| 48 giờ | MAE | 328.80 | 360.50 | 339.51 | 442.30 |
| 24 giờ | MAE | 181.20 | 198.39 | 201.12 | 350.16 |

Cửa sổ lịch sử 168 giờ giảm sai số rõ rệt ở tầm 72 giờ nhưng làm tăng sai số ở tầm 24 và 48 giờ; vì vậy mặc định chỉ dùng 168 giờ cho tầm 72 giờ. Lựa chọn này được rút ra từ kết quả trên cửa sổ đánh giá của demo (một cửa sổ cuối tập kiểm định) và cần được kiểm chứng thêm.
