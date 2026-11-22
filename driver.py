# Chạy nhiều thí nghiệm song song trên một GPU, lưu kết quả gọn: ketqua.csv, loss.csv, dubao.npz
import os, re, json, time, glob, subprocess, numpy as np, pandas as pd

REPO = '/content/GDDPM'
PY = '/content/venv311/bin/python'
ROOT = '/content/drive/MyDrive/CK_PTDB/chuong5'
LOGS = '/content/logs'
KEYS = ['MAE', 'RMSE', 'CRPS', 'CRPS_Sum']
os.makedirs(LOGS, exist_ok=True)

def _tag(j):
    s = f"{j['version']}_h{j['H']}_s{j['seed']}"
    if j['version'] == 'B2': s += f"_n{j['noise']}"
    if j.get('context', 24) != 24: s += f"_c{j['context']}"
    if j.get('shift', 0): s += f"_sh{j['shift']}"
    return s

def _read_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

def run_batch(name, jobs, parallel=5, extra=()):
    """name: thư mục con trên Drive (B1, B2, chon_nhieu); jobs: list dict(version, H, seed, noise, shift)."""
    out = f'{ROOT}/{name}'; tmp = f'{out}/tmp'
    os.makedirs(tmp, exist_ok=True)
    res_path, loss_path = f'{out}/ketqua.csv', f'{out}/loss.csv'
    done = set(_read_csv(res_path).get('tag', pd.Series(dtype=str)))
    todo = [j for j in jobs if _tag(j) not in done]
    print(f'{name}: {len(jobs) - len(todo)} lần chạy đã có, còn {len(todo)}. Chạy song song {parallel}.', flush=True)
    threads = max(1, (os.cpu_count() or 2) // parallel)
    running = []
    t_all = time.time()
    while todo or running:
        while todo and len(running) < parallel:
            j = todo.pop(0); tag = _tag(j)
            cmd = [PY, 'run_exp.py', '--version', j['version'], '--horizon', str(j['H']), '--seed', str(j['seed']),
                   '--noise', str(j.get('noise', 0.05)), '--shift', str(j.get('shift', 0)),
                   '--context', str(j.get('context', 24)),
                   '--threads', str(threads), '--out', f'{tmp}/{tag}.npz', *extra]
            f = open(f'{LOGS}/{tag}.log', 'w')
            pr = subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                                  env={**os.environ, 'MPLBACKEND': 'Agg'})
            running.append((pr, f, j, tag, time.time()))
        time.sleep(5)
        for item in running[:]:
            pr, f, j, tag, t0 = item
            if pr.poll() is None:
                continue
            running.remove(item); f.close()
            txt = open(f'{LOGS}/{tag}.log').read()
            m = re.search(r'^RESULT (.*)$', txt, re.M)
            mins = (time.time() - t0) / 60
            if not m:
                print(f'{tag}: LỖI sau {mins:.1f} phút. Cuối log:\n' + ''.join(txt.splitlines(True)[-6:]), flush=True)
                continue
            r = json.loads(m.group(1)); r['tag'] = tag; r['phut'] = round(mins, 1)
            pd.concat([_read_csv(res_path), pd.DataFrame([r])]).to_csv(res_path, index=False)
            loss = {}
            for e, l in re.findall(r'epoch=(\d+)/\d+, avg_loss=([0-9.]+)', txt):
                loss[int(e)] = float(l)
            pd.concat([_read_csv(loss_path), pd.DataFrame([{'tag': tag, **{f'ep{e}': v for e, v in sorted(loss.items())}}])]).to_csv(loss_path, index=False)
            print(f"{tag} ({mins:.1f} phút): MAE {r['MAE']:.2f} | RMSE {r['RMSE']:.2f} | CRPS {r['CRPS']:.4f}", flush=True)
    # gộp mẫu dự báo thành một file
    files = sorted(glob.glob(f'{tmp}/*.npz'))
    if files:
        arrs = {}
        old = f'{out}/dubao.npz'
        if os.path.exists(old):
            arrs.update(dict(np.load(old)))
        for fn in files:
            d = np.load(fn); t = os.path.basename(fn)[:-4]
            arrs[f'{t}__samples'], arrs[f'{t}__target'] = d['samples'], d['target']
        np.savez_compressed(old, **arrs)
        for fn in files: os.remove(fn)
    print(f'Xong {name} sau {(time.time() - t_all) / 60:.1f} phút.', flush=True)
    return _read_csv(res_path)

def load_b0():
    """Đọc kết quả B0 (đã chạy hôm trước) từ các file log trên Drive."""
    rows = []
    for H in (72, 48, 24):
        for S in range(5):
            txt = open(f'{ROOT}/B0/B0_h{H}_s{S}.log').read()
            g = lambda k: float(re.search(rf'^{k}: ([0-9.eE+-]+)', txt, re.M).group(1))
            rows.append(dict(version='B0', H=H, seed=S, MAE=g('MAE'), RMSE=g('RMSE'), CRPS=g('CRPS'), CRPS_Sum=g('CRPS-Sum')))
    return pd.DataFrame(rows)

def compare(base, new, label_base, label_new):
    """Bảng trung bình ± độ lệch chuẩn và kiểm định t ghép cặp theo seed."""
    from scipy.stats import ttest_rel
    rows = []
    for H in (72, 48, 24):
        a = base[base.H == H].sort_values('seed'); b = new[new.H == H].sort_values('seed')
        if len(a) < 2 or len(b) < 2 or list(a.seed) != list(b.seed):
            continue
        for k in KEYS:
            x, y = a[k].values, b[k].values
            p = ttest_rel(y, x).pvalue
            rows.append({'Tầm': f'{H}h', 'Chỉ số': k,
                         label_base: f'{x.mean():.4f} ± {x.std(ddof=1):.4f}',
                         label_new: f'{y.mean():.4f} ± {y.std(ddof=1):.4f}',
                         'Thay đổi (%)': f'{(y.mean() - x.mean()) / x.mean() * 100:+.1f}',
                         'Số seed tốt hơn': f'{int((y < x).sum())}/{len(x)}', 'p': f'{p:.3f}'})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    return t
