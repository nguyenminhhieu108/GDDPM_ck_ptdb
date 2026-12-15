# Chạy toàn bộ phân tích XAI rồi in bảng tổng hợp. Cần run_xai.py ở /content
# Ô 3: chạy. Seed 0 chạy trước. Bị ngắt thì chạy lại ô 1, 2, 3: lần chạy đã xong được bỏ qua.
import os, re, time, subprocess, pandas as pd

SEEDS, PARALLEL = [0, 1, 2, 3, 4], 5
REPO, PY, SCRIPT = '/content/GDDPM_xai', '/content/venv311/bin/python', '/content/run_xai.py'
ROOT = '/content/drive/MyDrive/CK_PTDB'
OUT, LOGS = f'{ROOT}/xai', '/content/logs_xai'
EXTRA = []
os.makedirs(OUT, exist_ok=True); os.makedirs(LOGS, exist_ok=True)

def old_mae(v, s):
    path = f'{ROOT}/chuong5/{v}/ketqua.csv'
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d = d[d.tag == f'{v}_h72_s{s}' + ('_c168' if v == 'B3' else '')]
    return float(d.MAE.iloc[0]) if len(d) else None

# seed 0 trước, sau đó B3 (chạy lâu hơn) trước B1 để tổng thời gian ngắn nhất
jobs = [('B1', 0), ('B3', 0)] + [(v, s) for v in ('B3', 'B1') for s in SEEDS if s != 0]
todo = [(v, s) for v, s in jobs if s in SEEDS and not os.path.exists(f'{OUT}/{v}_s{s}.done')]

# chạy thử rất ngắn trên GPU (1-2 phút): có lỗi thì dừng ngay, không mất cả giờ
if todo:
    for v in ('B3',):
        r = subprocess.run([PY, '-W', 'ignore', SCRIPT, '--repo', REPO, '--version', v, '--out', f'{LOGS}/thu',
                            '--epochs', '1', '--batches', '2', '--windows', '1', '--samples', '2', '--bien'],
                           capture_output=True, text=True, env={**os.environ, 'MPLBACKEND': 'Agg'})
        if r.returncode != 0:
            raise SystemExit(f'Chạy thử {v} bị lỗi, gửi đoạn này cho Claude:\n' + (r.stdout + r.stderr)[-3000:])
        print(f'Chạy thử {v}: đạt', flush=True)
print(f'Còn {len(todo)} lần chạy, song song {PARALLEL}.', flush=True)
running, shown, t_all, t_use = [], {}, time.time(), time.time()

def usage():
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True).stdout.split(',')
        gpu = f'GPU {q[0].strip()}%, bộ nhớ {float(q[1]) / 1024:.1f}/{float(q[2]) / 1024:.1f} GB'
    except Exception:
        gpu = 'GPU ?'
    return f'[{(time.time() - t_all) / 60:.0f} phút] {gpu}, CPU {os.getloadavg()[0] / os.cpu_count() * 100:.0f}%, đang chạy {len(running)}'
while todo or running:
    while todo and len(running) < PARALLEL:
        v, s = todo.pop(0); tag = f'{v}_s{s}'
        cmd = [PY, '-W', 'ignore', SCRIPT, '--repo', REPO, '--version', v, '--seed', str(s), '--out', OUT,
               '--threads', str(max(1, (os.cpu_count() or 2) // PARALLEL)), *EXTRA] + (['--kiemtra', '--bien'] if s == 0 else [])
        f = open(f'{LOGS}/{tag}.log', 'w')
        running.append((subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, 'MPLBACKEND': 'Agg'}), f, v, s, tag))
    time.sleep(10)
    if time.time() - t_use > 180:
        print(usage(), flush=True); t_use = time.time()
    for item in running[:]:
        pr, f, v, s, tag = item
        code = pr.poll()                      # hỏi trạng thái trước khi đọc log để không sót dòng cuối
        txt = open(f'{LOGS}/{tag}.log', errors='ignore').read()
        lines = re.findall(r'\[ *[0-9.]+ phút\][^\r\n]*', txt)
        for line in lines[shown.get(tag, 0):]:
            m = re.search(r'"MAE": ([0-9.]+)', line)
            if m and old_mae(v, s):
                new, old = float(m.group(1)), old_mae(v, s)
                line = f'{line.split("]")[0]}] đối chiếu MAE: mới {new:.2f} | cũ {old:.2f} | lệch {(new - old) / old * 100:+.1f}%'
            print(f'{tag} {line}', flush=True)
        shown[tag] = len(lines)
        if code is not None:
            running.remove(item); f.close()
            if code != 0:
                print(f'{tag}: LỖI. Cuối log:\n' + '\n'.join(txt.splitlines()[-8:]), flush=True)
print(f'Xong sau {(time.time() - t_all) / 60:.1f} phút.')

# Ô 4: bảng tổng hợp (chạy được cả khi mới xong một phần)
import glob, pandas as pd
OUT = '/content/drive/MyDrive/CK_PTDB/xai'
files = [f for f in glob.glob(f'{OUT}/B?_s?.csv')]
if not files:
    raise SystemExit('Chưa có kết quả nào')
d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
d.to_csv(f'{OUT}/xai_tat_ca.csv', index=False)
pd.set_option('display.width', 200)
print('Số seed:', d.groupby('version').seed.nunique().to_dict(), '| số cửa sổ:', d['shift'].nunique())
load = d[d.bien == 'Electric_demand']
goc = load[load.cach == 'goc']

print('\n=== TN1a. Trung bình mọi cửa sổ, MAE của 9 biến (trung bình ± độ lệch chuẩn theo seed)')
all9 = d[(d.bien == 'tat_ca_9') & (d.ngay == 0) & (d.cach == 'goc')]
print(all9.groupby(['version', 'seed']).MAE.mean().groupby('version').agg(['mean', 'std']).round(1))
w = all9.groupby(['shift', 'version']).MAE.mean().unstack()
if {'B1', 'B3'} <= set(w.columns):
    print(f'B3 tốt hơn B1 ở {(w.B3 < w.B1).sum()}/{len(w.dropna())} cửa sổ')

print('\n=== TN1b. Phụ tải theo thứ của cửa sổ lịch sử (0 = thứ Hai, 6 = Chủ nhật)')
print(goc[goc.ngay == 0].groupby(['version', 'thu'])[['MAE', 'lech']].mean().unstack(0).round(0))

print('\n=== TN2. Thay giá trị trễ tự sinh bằng giá trị thật (phụ tải)')
two = load[load.cach.isin(['goc', 'giatri_that']) & (load.ngay > 0)]
print('Cửa sổ chính 23-26/05:')
print(two[two['shift'] == 0].groupby(['version', 'ngay', 'cach'])[['MAE', 'lech']].mean().unstack().round(0))
print('Trung bình mọi cửa sổ:')
print(two.groupby(['version', 'ngay', 'cach'])[['MAE', 'lech']].mean().unstack().round(0))

key = ['version', 'seed', 'shift', 'bien', 'ngay']
base = d[d.cach == 'goc'][key + ['MAE']].rename(columns={'MAE': 'MAE_goc'})
c = d[d.cach.str.startswith('che_')].merge(base, on=key)
c['I'] = c.MAE - c.MAE_goc
groups = c[~c.cach.str.startswith('che_bien_')]
print('\n=== TN3a. Mức tăng MAE phụ tải khi che từng nhóm, theo ngày (ngay 0 = cả 72 giờ)')
print(groups[groups.bien == 'Electric_demand'].groupby(['version', 'cach', 'ngay']).I.mean().unstack().round(0))
print('\n=== TN3b. Như trên, cho từng đầu ra, cả 72 giờ')
print(groups[(groups.bien != 'tat_ca_9') & (groups.ngay == 0)].groupby(['version', 'cach', 'bien']).I.mean().unstack().round(0))
v = c[c.cach.str.startswith('che_bien_') & (c.bien == 'Electric_demand') & (c.ngay == 0)]
if len(v):
    print('\n=== TN3c. Mức tăng MAE phụ tải khi che từng biến (seed 0)')
    print(v.assign(cach=v.cach.str.replace('che_bien_', '')).groupby(['cach', 'version']).I.mean().unstack().round(0))
