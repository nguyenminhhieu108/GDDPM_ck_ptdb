# Phân tích XAI cho G-DDPM (Use case 1, tầm 72 giờ). Huấn luyện giống hệt run_exp.py, sau đó chỉ chạy dự báo.
# TN1: 14 cửa sổ đánh giá; TN2: thay giá trị trễ tự sinh bằng giá trị thật; TN3: che đầu vào.
import argparse, json, os, random, sys, time
import numpy as np, pandas as pd, torch

p = argparse.ArgumentParser()
p.add_argument('--repo', required=True)
p.add_argument('--version', required=True, choices=['B1', 'B3'])
p.add_argument('--seed', type=int, default=0)
p.add_argument('--out', required=True)
p.add_argument('--epochs', type=int, default=20)
p.add_argument('--batches', type=int, default=100)
p.add_argument('--windows', type=int, default=14)
p.add_argument('--samples', type=int, default=100)
p.add_argument('--chunk', type=int, default=98)       # số tổ hợp (cửa sổ, cách che) chạy cùng lúc
p.add_argument('--horizon', type=int, default=72)
p.add_argument('--kiemtra', action='store_true')       # dự báo lại như run_exp.py để đối chiếu
p.add_argument('--bien', action='store_true')          # che thêm từng biến trong 9 biến
p.add_argument('--threads', type=int, default=0)
a = p.parse_args()

sys.path.insert(0, os.path.abspath(a.repo))
from gluonts.dataset.common import ListDataset
from gluonts.dataset.loader import InferenceDataLoader
from gluonts.dataset.multivariate_grouper import MultivariateGrouper
from gluonts.evaluation.backtest import make_evaluation_predictions
from gluonts.torch.batchify import batchify
from Algorithm import GDDPMEstimator
from pts import Trainer

T0 = time.time()
def log(msg): print(f'[{(time.time() - T0) / 60:5.1f} phút] {msg}', flush=True)

if a.threads > 0:
    torch.set_num_threads(a.threads)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

# ---------- dữ liệu và huấn luyện: giống run_exp.py ----------
X_f = pd.read_csv(os.path.join(a.repo, 'Data/Renew.csv'), index_col='Time', parse_dates=True).resample('1h').mean()
T = X_f.shape[0]
N = X_f.shape[1] - 3
names = list(X_f.columns[3:])
test_len = round(0.2 * T); val_len = round(0.2 * T)
X = X_f.to_numpy().T
edge_index = np.nonzero(np.ones((N, N)))
train_ds = ListDataset([{"target": x, "start": X_f.index[0]} for x in X[3:, :-(val_len + test_len)]], freq="1h")
dataset_train = MultivariateGrouper(max_target_dim=N)(train_ds)

def val_window(shift, cut=0):
    ds = ListDataset([{"target": x, "start": X_f.index[-(val_len + test_len)]}
                      for x in X[3:, -(val_len + test_len):-test_len - shift - cut]], freq="1h")
    return list(MultivariateGrouper(max_target_dim=N)(ds))[0]

H = a.horizon
M = 168 if a.version == 'B3' else 24
estimator = GDDPMEstimator(
    target_dim=N, prediction_length=H, context_length=M, cell_type='GRU',
    input_size=76, freq="1h", loss_type='l2', scaling=True, diff_steps=100, beta_end=0.1, beta_schedule="linear",
    edge_index=edge_index, edge_weight=None, fix_graph=True, fix_embed=True, lag_noise=0.0,
    trainer=Trainer(device=device, epochs=a.epochs, learning_rate=1e-3,
                    num_batches_per_epoch=a.batches, batch_size=64))
predictor = estimator.train(dataset_train, num_workers=0, prefetch_factor=None)
log('huấn luyện xong')

os.makedirs(a.out, exist_ok=True)
tag = f'{a.version}_s{a.seed}'

# ---------- kiểm tra: dự báo đúng như run_exp.py để đối chiếu với kết quả cũ ----------
if a.kiemtra:
    fc_it, ts_it = make_evaluation_predictions(dataset=[val_window(0)], predictor=predictor, num_samples=100)
    fc, ts = list(fc_it), list(ts_it)
    true0 = ts[0].values[-H:, :]
    check = dict(version=a.version, seed=a.seed, MAE=float(np.abs(true0 - fc[0].mean).mean()),
                 RMSE=float(np.sqrt(((true0 - fc[0].mean) ** 2).mean())))
    log('KIEMTRA ' + json.dumps(check))
    pd.DataFrame([check]).to_csv(f'{a.out}/{tag}_kiemtra.csv', index=False)

# ---------- chuẩn bị các cửa sổ ----------
SHIFTS = [24 * i for i in range(a.windows)]
net = predictor.prediction_net.eval()
# bỏ H giờ cuối vì bộ nạp dữ liệu dự báo phần nằm SAU chuỗi đầu vào
batch = next(iter(InferenceDataLoader([val_window(s, cut=H) for s in SHIFTS], transform=predictor.input_transform,
                                      batch_size=len(SHIFTS), stack_fn=lambda d: batchify(d, device))))
truth = np.stack([X[3:, T - test_len - s - H:T - test_len - s].T for s in SHIFTS])          # (cửa sổ, H, biến)
truth_t = torch.tensor(truth, dtype=torch.float32, device=device)
# thứ của giờ cuối cùng trong cửa sổ lịch sử (0 = thứ Hai)
hist_day = [int(X_f.index[T - test_len - s - H - 1].dayofweek) for s in SHIFTS]
LAGS = list(net.lags_seq)                                                                    # [1, 24, 168]

CONDS = ['goc', 'giatri_that', 'che_tre1', 'che_tre24', 'che_tre168', 'che_gio', 'che_thu']
if a.bien:
    CONDS += [f'che_bien_{v}' for v in names]

# ---------- che đầu vào: bọc hàm unroll(), không sửa mã trong Algorithm/ ----------
ctl = {}
orig_unroll = net.unroll
def unroll(lags, scale, time_feat, **kw):
    conds, win = ctl['conds'], ctl['win']
    n_rows = len(conds)
    rep = lags.shape[0] // n_rows
    if kw['unroll_length'] > 1:
        ctl['step'] = 0                                   # lượt đọc cửa sổ lịch sử
    lag_mask = ctl['lag_mask'].repeat_interleave(rep, 0).unsqueeze(1)
    lags = torch.where(lag_mask, scale.unsqueeze(-1).expand_as(lags), lags)   # sau chuẩn hóa bằng 1
    time_feat = time_feat.masked_fill(ctl['time_mask'].repeat_interleave(rep, 0).unsqueeze(1), 0.0)
    if kw['unroll_length'] == 1:                          # một bước dự báo
        k = ctl['step']; ctl['step'] += 1
        rows = ctl['oracle_rows']
        if len(rows):
            idx = (rows[:, None] * rep + torch.arange(rep, device=device)[None, :]).reshape(-1)
            lags = lags.clone()
            for i, lag in enumerate(LAGS):
                if k - lag >= 0:                          # giá trị trễ nằm trong khoảng dự báo
                    lags[idx, 0, :, i] = truth_t[win[rows], k - lag].repeat_interleave(rep, 0)
    return orig_unroll(lags=lags, scale=scale, time_feat=time_feat, **kw)
net.unroll = unroll

# ---------- tăng tốc nhánh đồ thị: đồ thị đầy đủ nên tổng theo cạnh = tổng theo nút của từng mẫu ----------
def dense_graph(conv):
    def forward(x, edge_index, edge_weight=None):
        if x.shape[1] < conv.out_channels:
            x = torch.cat([x, x.new_zeros(x.shape[0], conv.out_channels - x.shape[1])], dim=1)
        m = (x @ conv.weight[0]).view(-1, N, conv.out_channels).sum(1, keepdim=True).expand(-1, N, -1)
        return conv.rnn(m.reshape(x.shape[0], -1), x)
    return forward

def speed_up_graph():
    convs = [layer.dilated_conv2 for layer in net.diffusion.denoise_fn.residual_layers]
    ei = torch.tensor(np.array(edge_index), device=device)
    ei = torch.cat([ei, ei + N], dim=1)                     # hai mẫu để kiểm tra
    x = torch.randn(2 * N, convs[0].out_channels, device=device)
    with torch.no_grad():
        old = convs[0](x, ei)
        gap = (old - dense_graph(convs[0])(x, ei)).abs().max().item()
    if gap < 1e-4:
        for c in convs:
            c.forward = dense_graph(c)
        log(f'tăng tốc nhánh đồ thị: bật (sai khác {gap:.1e})')
    else:
        log(f'tăng tốc nhánh đồ thị: tắt (sai khác {gap:.1e})')
speed_up_graph()

# ---------- dùng chung nhiễu khuếch tán cho mọi tổ hợp để so sánh công bằng ----------
diff = net.diffusion
def p_sample_loop(shape, cond):
    b = shape[0]; rows = b // a.samples
    def noise():
        return torch.randn((a.samples, *shape[1:]), device=cond.device).repeat(rows, *([1] * (len(shape) - 1)))
    img = noise()
    for i in reversed(range(diff.num_timesteps)):
        t = torch.full((b,), i, device=cond.device, dtype=torch.long)
        mean, _, logvar = diff.p_mean_variance(x=img, cond=cond, t=t, clip_denoised=False)
        z = noise()
        img = mean + (0.5 * logvar).exp() * z if i > 0 else mean
    return img
diff.p_sample_loop = p_sample_loop
net.num_parallel_samples = a.samples

def forecast(pairs):
    """pairs: danh sách (chỉ số cửa sổ, cách che). Trả về mẫu (tổ hợp, mẫu, H, biến)."""
    win = torch.tensor([w for w, _ in pairs], device=device)
    conds = [c for _, c in pairs]
    lag_mask = torch.zeros(len(pairs), N, len(LAGS), dtype=torch.bool, device=device)
    time_mask = torch.zeros(len(pairs), 4, dtype=torch.bool, device=device)      # cos giờ, sin giờ, cos thứ, sin thứ
    for r, c in enumerate(conds):
        if c.startswith('che_tre'):
            lag_mask[r, :, LAGS.index(int(c[len('che_tre'):]))] = True
        elif c.startswith('che_bien_'):
            lag_mask[r, names.index(c[len('che_bien_'):]), :] = True
        elif c == 'che_gio':
            time_mask[r, 0:2] = True
        elif c == 'che_thu':
            time_mask[r, 2:4] = True
    ctl.update(conds=conds, win=win, lag_mask=lag_mask, time_mask=time_mask, step=0,
               oracle_rows=torch.tensor([r for r, c in enumerate(conds) if c == 'giatri_that'], dtype=torch.long, device=device))
    torch.manual_seed(1000 + a.seed); torch.cuda.manual_seed_all(1000 + a.seed)
    with torch.no_grad():
        out = net(*[batch[k][win] for k in predictor.input_names])
    return out.cpu().numpy()

Q = np.arange(1, 20) / 20.0
def metrics(s, y):
    """s: (mẫu, giờ), y: (giờ,)"""
    mean = s.mean(0)
    qs = np.quantile(s, Q, axis=0)
    crps = np.mean([2 * np.abs((y - qv) * ((y <= qv) - q)).sum() for q, qv in zip(Q, qs)]) / max(np.abs(y).sum(), 1e-9)
    lo, hi = np.quantile(s, [0.05, 0.95], axis=0)
    return dict(MAE=float(np.abs(mean - y).mean()), lech=float((mean - y).mean()),
                phu90=float(((y >= lo) & (y <= hi)).mean()), CRPS=float(crps))

def evaluate(pairs, samples):
    rows = []
    for (w, c), s in zip(pairs, samples):
        base = dict(version=a.version, seed=a.seed, shift=SHIFTS[w], thu=hist_day[w], cach=c)
        days = [(0, slice(0, H))] + [(d + 1, slice(24 * d, 24 * (d + 1))) for d in range(H // 24)]
        for day, sl in days:
            mean = s.mean(0)[sl]; y = truth[w][sl]
            rows.append({**base, 'bien': 'tat_ca_9', 'ngay': day, 'MAE': float(np.abs(mean - y).mean()),
                         'RMSE': float(np.sqrt(((mean - y) ** 2).mean()))})
            for v in ('PV_production', 'Wind_production', 'Electric_demand'):
                j = names.index(v)
                rows.append({**base, 'bien': v, 'ngay': day, **metrics(s[:, sl, j], truth[w][sl, j])})
    return rows

# ---------- chạy: phần quan trọng trước, ghi file sau mỗi lượt ----------
W = range(len(SHIFTS))
todo = [(w, c) for c in CONDS for w in W]           # goc, giatri_that, rồi các nhóm, cuối cùng từng biến
results, chunk, done = [], a.chunk, 0
while done < len(todo):
    pairs = todo[done:done + chunk]
    try:
        samples = forecast(pairs)
    except RuntimeError as e:                       # GPU hết bộ nhớ: giảm một nửa rồi chạy lại
        if 'out of memory' not in str(e).lower() or chunk <= 4:
            raise
        chunk //= 2; torch.cuda.empty_cache(); log(f'hết bộ nhớ, giảm chunk còn {chunk}')
        continue
    results += evaluate(pairs, samples)
    done += len(pairs)
    pd.DataFrame(results).to_csv(f'{a.out}/{tag}.csv', index=False)
    log(f'đã xong {done}/{len(todo)} tổ hợp')
open(f'{a.out}/{tag}.done', 'w').write('ok')
log('XONG')
