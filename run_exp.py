# Chạy một thí nghiệm G-DDPM trên Use case 1 (giữ nguyên cấu hình và cách đánh giá của demo tác giả).
# B0: code tác giả + GRU; B1: B0 + sửa nhánh đồ thị và embedding; B2: B1 + nhiễu giá trị trễ khi huấn luyện;
# B3: B1 + cửa sổ lịch sử dài hơn (--context).
import argparse, json, os, random, sys
import numpy as np, pandas as pd, torch

p = argparse.ArgumentParser()
p.add_argument('--version', default='B3', choices=['B0', 'B1', 'B2', 'B3'])
p.add_argument('--horizon', type=int, default=24)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--noise', type=float, default=0.2)   # chỉ dùng cho B2, mức xét chọn ở bảng 5.6 trong báo cáo
p.add_argument('--context', type=int, default=None)   # độ dài cửa sổ lịch sử (giờ); mặc định: 168 nếu B3 và horizon >= 72, còn lại 24 như bài báo
p.add_argument('--shift', type=int, default=0)        # lùi cửa sổ đánh giá (giờ); 0 = cửa sổ chuẩn của tác giả
p.add_argument('--out', default=None)                 # file .npz lưu mẫu dự báo
p.add_argument('--epochs', type=int, default=20)
p.add_argument('--batches', type=int, default=100)
p.add_argument('--threads', type=int, default=0)
a = p.parse_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gluonts.dataset.common import ListDataset
from gluonts.dataset.multivariate_grouper import MultivariateGrouper
from gluonts.evaluation.backtest import make_evaluation_predictions
from gluonts.evaluation import MultivariateEvaluator
from Algorithm import GDDPMEstimator
from pts import Trainer

if a.threads > 0:
    torch.set_num_threads(a.threads)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

here = os.path.dirname(os.path.abspath(__file__))
X_f = pd.read_csv(os.path.join(here, 'Data/Renew.csv'), index_col='Time', parse_dates=True).resample('1h').mean()
T = X_f.shape[0]
N = X_f.shape[1] - 3
test_len = round(0.2 * T); val_len = round(0.2 * T)
X = X_f.to_numpy().T
A = np.ones((N, N))
edge_index = np.nonzero(A)
end = -test_len - a.shift
train_ds = ListDataset([{"target": x, "start": X_f.index[0]} for x in X[3:, :-(val_len + test_len)]], freq="1h")
val_ds = ListDataset([{"target": x, "start": X_f.index[-(val_len + test_len)]} for x in X[3:, -(val_len + test_len):end]], freq="1h")
dataset_train = MultivariateGrouper(max_target_dim=N)(train_ds)
dataset_val = MultivariateGrouper(max_target_dim=N)(val_ds)

H = a.horizon
M = a.context if a.context is not None else (168 if a.version == 'B3' and H >= 72 else 24)
fix = a.version in ('B1', 'B2', 'B3')
estimator = GDDPMEstimator(
    target_dim=N, prediction_length=H, context_length=M, cell_type='GRU',
    input_size=76 if fix else 40,            # 3 trễ x 9 biến + 9 x chiều embedding + 4 đặc trưng thời gian
    freq="1h", loss_type='l2', scaling=True, diff_steps=100, beta_end=0.1, beta_schedule="linear",
    edge_index=edge_index, edge_weight=None,
    fix_graph=fix, fix_embed=fix, lag_noise=a.noise if a.version == 'B2' else 0.0,
    trainer=Trainer(device=device, epochs=a.epochs, learning_rate=1e-3,
                    num_batches_per_epoch=a.batches, batch_size=64))
predictor = estimator.train(dataset_train, num_workers=0, prefetch_factor=None)

forecast_it, ts_it = make_evaluation_predictions(dataset=dataset_val, predictor=predictor, num_samples=100)
forecasts, targets = list(forecast_it), list(ts_it)
true = targets[0].values[-H:, :]
mean = forecasts[0].mean
ev = MultivariateEvaluator(quantiles=(np.arange(20) / 20.0)[1:], target_agg_funcs={'sum': np.sum})
agg, _ = ev(targets, forecasts, num_series=1)
res = dict(version=a.version, H=H, seed=a.seed, noise=a.noise if a.version == 'B2' else 0.0, context=M, shift=a.shift,
           MAE=float(np.abs(true - mean).mean()), RMSE=float(np.sqrt(((true - mean) ** 2).mean())),
           CRPS=float(agg["mean_wQuantileLoss"]), CRPS_Sum=float(agg["m_sum_mean_wQuantileLoss"]))
if a.out:
    np.savez_compressed(a.out, samples=forecasts[0].samples, target=true)
print('RESULT ' + json.dumps(res), flush=True)
