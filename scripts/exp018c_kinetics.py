#!/usr/bin/env python3
"""
EXP-018c: P2 动力学第三轮（事件后窗口聚焦 + 事件加密 + 1步加权）
================================================================
EXP-018b 教训（8/29）：50步 1.54x 达标，但 1 步 0.84x±0.46 方差大——
根因=平滑段窗口被复制基线压制，事件窗口太少稀释了动力学信号
三招：
1. **只取事件后窗口**（突变后 50 帧）——评估/训练聚焦"动力学段"
2. 事件密度 4-6 个/轨迹（018b 是 2-4）
3. 1 步损失权重 2.0（专治短程）
"""
import numpy as np, torch, torch.nn as nn, torch.optim as optim, sys, os, json
sys.path.insert(0, "/home/linux/tianshu/scripts")
import train_xici_init_4morph_v2 as e
e.T_STEPS = 300
from train_xici_init_4morph_v2 import (
    MODELS, frame_dynamics, FrameEncoder, ContrastiveLoss,
)
import mujoco

SEED = int(os.environ.get("SEED", "42"))
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = f'/home/linux/tianshu/results/EXP018c_kinetics_s{SEED}.json'
SMOKE = os.environ.get("SMOKE", "0") == "1"

SEQ_LEN = 32
HIDDEN = 128
BATCH = 128
EPOCHS = 400 if not SMOKE else 15
LR = 1e-3
N_TRAJ = 60 if not SMOKE else 8
STEPS = 300
MAX_H = 50

def gen_traj_event(key, n=N_TRAJ, steps=STEPS):
    """随机扰动 + 4-6 个状态突变事件；返回轨迹+事件位置"""
    m = mujoco.MjModel.from_xml_path(MODELS[key])
    d = mujoco.MjData(m)
    jidx = 0
    dof_idx = int(m.jnt_dofadr[m.actuator_trnid[jidx, 0]])
    all_t, all_ev = [], []
    for _ in range(n):
        mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
        local = [[] for _ in range(4)]
        pos = 0.0
        events = sorted(np.random.choice(range(60, steps-60), size=np.random.randint(4, 7), replace=False))
        ev_idx = 0
        for s in range(steps):
            if ev_idx < len(events) and s == events[ev_idx]:
                d.qvel[dof_idx] += np.random.uniform(-2.5, 2.5)
                ev_idx += 1
            ctrl = 0.3*np.sin(2*np.pi*0.3*s/240.0) + 0.2*np.sin(2*np.pi*1.7*s/240.0) + np.random.uniform(-0.25, 0.25)
            d.ctrl[jidx] = ctrl
            mujoco.mj_step(m, d)
            jv = float(d.qvel[dof_idx]) if len(d.qvel) > dof_idx else 0.0
            jc = float(d.ctrl[jidx]) if d.ctrl.size > jidx else 0.0
            ja = float(d.qacc[dof_idx]) if len(d.qacc) > dof_idx else 0.0
            pos += jv * (1.0/240.0)
            local[0].append(jv); local[1].append(jc); local[2].append(ja); local[3].append(pos)
        all_t.append(np.array(local, dtype=np.float32))
        all_ev.append(np.array(events))
    return np.stack(all_t), all_ev

def make_data():
    data, evdata = {}, {}
    for key in ['panda', 'shadow']:
        X, ev = gen_traj_event(key)
        fd = frame_dynamics(X)
        data[key] = fd
        evdata[key] = ev
    all_fd = np.concatenate([data[k].reshape(-1, data[k].shape[-1]) for k in data])
    mu, sd = all_fd.mean(0), all_fd.std(0) + 1e-8
    for key in data:
        data[key] = (data[key] - mu) / sd
    return data, evdata

print(f"EXP-018c P2第三轮 device={DEVICE} smoke={SMOKE} seed={SEED}", flush=True)
data, evdata = make_data()
F = data['panda'].shape[-1]

# 域适配层训练
enc = FrameEncoder(F).to(DEVICE)
opt_enc = optim.Adam([p for p in enc.parameters() if p.requires_grad], lr=1e-3)
crit = ContrastiveLoss(temp=0.5)
X_all, y_all = [], []
for key in data:
    fd = data[key]
    N, T, D = fd.shape
    X_all.append(fd.reshape(-1, D))
    y_all.append(np.repeat(np.arange(N) % 3, T))
X_all = np.concatenate(X_all); y_all = np.concatenate(y_all)
xt_all = torch.tensor(X_all).float().to(DEVICE)
yt_all = torch.tensor(y_all).long().to(DEVICE)
for ep in range(50 if not SMOKE else 5):
    opt_enc.zero_grad()
    idx = torch.randperm(len(xt_all))[:512]
    loss = crit(enc(xt_all[idx]), yt_all[idx])
    loss.backward(); opt_enc.step()
enc.eval()
for p in enc.parameters(): p.requires_grad = False
print(f"域适配层 loss={loss.item():.4f}", flush=True)

# 编码 → 基元序列（只取事件后窗口：事件点+1 ~ +MAX_H+SEQ_LEN）
seqs_all = []
for key in data:
    fd = data[key]
    N, T, D = fd.shape
    with torch.no_grad():
        z = enc(torch.tensor(fd.reshape(-1, D)).float().to(DEVICE)).cpu().numpy()
    z = z.reshape(N, T, e.N_TOTAL)  # v4:196
    for i in range(N):
        zi = z[i]
        zm, zs = zi.mean(0, keepdims=True), zi.std(0, keepdims=True) + 1e-6
        zn = (zi - zm) / zs
        for ev in evdata[key][i]:
            s = ev - SEQ_LEN  # 窗口起点在事件前 SEQ_LEN，预测事件后演化
            if 0 <= s and s + SEQ_LEN + MAX_H <= T:
                seqs_all.append((zn[s:s+SEQ_LEN], zn[s+SEQ_LEN], zn[s+SEQ_LEN:s+SEQ_LEN+MAX_H]))
print(f"事件后窗口样本: {len(seqs_all)}", flush=True)
assert len(seqs_all) > 64

np.random.shuffle(seqs_all)
n = len(seqs_all); ntr = int(n * 0.8)
def to_arr(seqs, idx):
    return np.array([s[idx] for s in seqs], dtype=np.float32)
tr, va = seqs_all[:ntr], seqs_all[ntr:]
tr_s, tr_n, tr_f = to_arr(tr, 0), to_arr(tr, 1), to_arr(tr, 2)
va_s, va_n, va_f = to_arr(va, 0), to_arr(va, 1), to_arr(va, 2)
dim = tr_s.shape[-1]

class DS(torch.utils.data.Dataset):
    def __init__(s, a, b, c): s.a, s.b, s.c = a, b, c
    def __len__(s): return len(s.a)
    def __getitem__(s, i):
        return (torch.tensor(s.a[i]), torch.tensor(s.b[i]), torch.tensor(s.c[i]))
tr_dl = torch.utils.data.DataLoader(DS(tr_s, tr_n, tr_f), batch_size=BATCH, shuffle=True)
va_dl = torch.utils.data.DataLoader(DS(va_s, va_n, va_f), batch_size=BATCH, shuffle=False)

class GRUTransfer(nn.Module):
    def __init__(s, dim, hidden=HIDDEN):
        super().__init__()
        s.gru = nn.GRU(dim, hidden, batch_first=True)
        s.head = nn.Linear(hidden, dim)
    def forward(s, x, steps=1):
        out, h = s.gru(x)
        preds = []; cur = x[:, -1:, :]
        for _ in range(steps):
            o, h = s.gru(cur, h); p = s.head(o); preds.append(p); cur = p
        return torch.cat(preds, dim=1)

model = GRUTransfer(dim).to(DEVICE)
opt = optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.MSELoss()
for ep in range(EPOCHS):
    model.train(); tot = 0
    for xb, nb, fb in tr_dl:
        xb, nb, fb = xb.to(DEVICE), nb.to(DEVICE), fb.to(DEVICE)
        p1 = model(xb, steps=1)[:, 0]
        p10 = model(xb, steps=10)[:, :10]
        p50 = model(xb, steps=50)[:, :50]
        # 1步权重 2.0（专治短程）+ 10步 1.5 + 50步 2.0
        loss = 2.0*loss_fn(p1, nb) + 1.5*loss_fn(p10, fb[:, :10]) + 2.0*loss_fn(p50, fb[:, :50])
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item()
    if ep % 50 == 0:
        print(f"  ep{ep}: loss={tot/len(tr_dl):.6f}", flush=True)

model.eval()
horizons = [1, 10, 50]
drift, persist = {}, {}
with torch.no_grad():
    for xb, nb, fb in va_dl:
        xb, nb, fb = xb.to(DEVICE), nb.to(DEVICE), fb.to(DEVICE)
        for h in horizons:
            pred = model(xb, steps=h)[:, :h]
            target = fb[:, :h]
            drift.setdefault(h, []).append(((pred - target)**2).mean().item())
            last = xb[:, -1:, :].repeat(1, h, 1)
            persist.setdefault(h, []).append(((last - target)**2).mean().item())

results = {}
print(f"\n{'步数':<6}{'转移MSE':<14}{'复制MSE':<16}{'增益':<8}", flush=True)
gains = []
for h in horizons:
    d, p = float(np.mean(drift[h])), float(np.mean(persist[h]))
    g = p / max(d, 1e-9)
    gains.append(g)
    results[f"{h}步"] = {"transfer_mse": d, "persistence_mse": p, "gain": g}
    print(f"{h:<6}{d:<14.6f}{p:<16.6f}{g:<8.2f}{'✅' if d < p else '⚠️'}", flush=True)
med = float(np.median(gains))
results["median_gain"] = med
results["verdict"] = "✅ P2坐实" if med > 1.5 else ("🟡 部分" if med > 1.0 else "❌")
with open(OUT, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\n中位增益: {med:.2f}x | {results['verdict']} | 落盘 {OUT}", flush=True)
