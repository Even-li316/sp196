#!/usr/bin/env python3
"""
EXP-018raw: 原始特征空间对照（论文"同一协议两空间"核心对照缺口）
================================================================
承接 EXP-018c（基元空间 6 seed：10步 1.46±0.67x / 50步 1.96±0.98x / 中位均值 1.63±1.05x）。
本实验=同一协议、同一 seed、同一数据生成（gen_traj_event），唯一差异：
  - 不做域适配层（FrameEncoder + ContrastiveLoss）
  - 不经过冻结 Xici144 编码（无 144 维基元空间）
  - GRU 转移算子直接作用于标准化后的 32 维原始帧特征（frame_dynamics 输出）

若原始空间转移同样显著优于复制基线 → 动力学可学性不依赖基元空间（对照证伪）；
若原始空间不优于/弱于复制基线而基元空间显著优于 → "学到状态动力学发生在基元
空间而非原始空间"主张的直接证据（论文 4.2 核心对照）。

评估协议与判据与 EXP-018c 逐项一致：事件后窗口、逐样本 z-score、多步损失
（1步权重2.0 + 10步1.5 + 50步2.0）、误差累积 1/10/50 步 vs copy 基线、中位增益。
verdict 判据同 EXP-018c（med>1.5=P2坐实 / >1.0=部分 / 否则❌）。
"""
import numpy as np, torch, torch.nn as nn, torch.optim as optim, sys, os, json
sys.path.insert(0, "/home/linux/tianshu/scripts")
import train_xici_init_4morph_v2 as e
e.T_STEPS = 300
from train_xici_init_4morph_v2 import (
    MODELS, frame_dynamics,
)
import mujoco

SEED = int(os.environ.get("SEED", "42"))
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = f'/home/linux/tianshu/results/EXP018raw_kinetics_s{SEED}.json'
SMOKE = os.environ.get("SMOKE", "0") == "1"

SEQ_LEN = 32
HIDDEN = 128
BATCH = 128
EPOCHS = 250 if not SMOKE else 15
LR = 1e-3
N_TRAJ = 60 if not SMOKE else 8
STEPS = 300
MAX_H = 50

def gen_traj_event(key, n=N_TRAJ, steps=STEPS):
    """随机扰动 + 4-6 个状态突变事件；返回轨迹+事件位置（与 EXP-018c 逐字节同源）"""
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

print(f"EXP-018raw 原始空间对照 device={DEVICE} smoke={SMOKE} seed={SEED}", flush=True)
data, evdata = make_data()
F = data['panda'].shape[-1]
assert F == 32, f"frame_dynamics 维度异常: {F}"

# 原始空间：不做域适配层/不做 Xici144 编码，直接逐样本 z-score 后取事件后窗口
seqs_all = []
for key in data:
    fd = data[key]
    N, T, D = fd.shape
    for i in range(N):
        zi = fd[i]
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
        # 1步权重 2.0 + 10步 1.5 + 50步 2.0（与 EXP-018c 逐项一致）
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
results["space"] = "raw_32d"
with open(OUT, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\n中位增益: {med:.2f}x | {results['verdict']} | 落盘 {OUT}", flush=True)
