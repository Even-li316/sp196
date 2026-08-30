#!/usr/bin/env python3
"""
EXP-006 语义层编码器 + 跨形态状态转移（GPU 版）
================================================
核心：训练一个"语义编码器"（不是随机投影）——用跨形态对比学习，
让语义相同的状态（Panda 整理动作 = Shadow 整理动作）在基元空间互相靠近。

设计：
1. 编码器：状态(4维) → 144 基元指纹（含互斥矩阵 + Top-K 稀疏，复用 xici 语义结构）
2. 对比学习：同形态同状态类（静止/慢速/快速）靠近；不同类推开
   —— 直接学"跨形态语义不变性"
3. 转移算子：在训练好的语义空间做 GRU 转移
4. 评估：跨形态代价 B/C —— 若 << 关节层(1393x) 且 << 随机基元层(610x) → 语义编码器有效

数据：Panda/Shadow 单关节三态轨迹（同 EXP-005）
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import mujoco, os, json

SEED = 42
SEQ_LEN = 32
HIDDEN = 128
BATCH = 256
EPOCHS_TRANSFER = 200
EPOCHS_ENC = 150
LR = 1e-3
N_SAMPLES = 60
T_STEPS = 64
N_P1, N_P2, N_P3 = 12, 78, 54
N_TOTAL = N_P1 + N_P2 + N_P3  # 144
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"设备: {DEVICE}")

MODELS = {
    "panda":  "/home/linux/tianshu/models/franka_emika_panda/panda.xml",
    "shadow": "/home/linux/tianshu/models/shadow_hand/right_hand.xml",
}

def dof_of_actuator(m, jidx):
    return int(m.jnt_dofadr[m.actuator_trnid[jidx, 0]])

def joint_feats(d, m, jidx, steps=T_STEPS):
    dof_idx = dof_of_actuator(m, jidx)
    feats = [[] for _ in range(4)]
    pos = 0.0
    for _ in range(steps):
        mujoco.mj_step(m, d)
        jv = float(d.qvel[dof_idx]) if len(d.qvel) > dof_idx else 0.0
        jc = float(d.ctrl[jidx]) if d.ctrl.size > jidx else 0.0
        ja = float(d.qacc[dof_idx]) if len(d.qacc) > dof_idx else 0.0
        pos += jv * (1.0 / 240.0)
        feats[0].append(jv); feats[1].append(jc); feats[2].append(ja); feats[3].append(pos)
    return np.array(feats, dtype=np.float32)

def generate_trajectories(model_key):
    xml = MODELS[model_key]
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    jidx = 0
    Xs, ys = [], []
    for _ in range(N_SAMPLES):
        mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
        for _ in range(100): mujoco.mj_step(m, d)
        Xs.append(joint_feats(d, m, jidx)); ys.append(0)
    for i in range(N_SAMPLES):
        mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
        amp = 0.15 + 0.1 * (i % 3)
        for s in range(100):
            d.ctrl[jidx] = amp * np.sin(2 * np.pi * 0.5 * s / 240.0)
            mujoco.mj_step(m, d)
        Xs.append(joint_feats(d, m, jidx)); ys.append(1)
    for i in range(N_SAMPLES):
        mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
        amp = 0.4 + 0.2 * (i % 3)
        for s in range(100):
            d.ctrl[jidx] = amp * np.sin(2 * np.pi * 2.0 * s / 240.0)
            mujoco.mj_step(m, d)
        Xs.append(joint_feats(d, m, jidx)); ys.append(2)
    return np.stack(Xs), np.array(ys)

# ===== 语义编码器（含互斥+稀疏约束）=====
class SemanticEncoder(nn.Module):
    """状态(4维) → 144基元指纹，含语义结构约束"""
    def __init__(self, in_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
        )
        self.head_p1 = nn.Linear(512, N_P1)   # 原子基元
        self.head_p2 = nn.Linear(512, N_P2)   # 二级组合
        self.head_p3 = nn.Linear(512, N_P3)   # 三级组合
        # 互斥矩阵（12基元：隐↔显、冖↔凵、辅↔弼 等互斥对）
        mutex_pairs = [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11)]  # 6对互斥
        M = np.zeros((N_P1, N_P1))
        for a,b in mutex_pairs:
            M[a,b] = M[b,a] = -5.0  # 强抑制
        self.register_buffer('mutex', torch.tensor(M, dtype=torch.float32))

    def forward(self, x):
        h = self.net(x)
        p1 = self.head_p1(h)          # (B, 12)
        p2 = self.head_p2(h)          # (B, 78)
        p3 = self.head_p3(h)          # (B, 54)
        # 互斥约束：p1 过互斥矩阵（抑制互斥对）
        p1 = p1 + torch.matmul(torch.softmax(p1, dim=-1), self.mutex)
        # Top-K 稀疏：L1 保留 top-4，L2 top-10，L3 top-4
        def topk_sparse(x, k):
            vals, idx = torch.topk(x, k, dim=-1)
            out = torch.zeros_like(x)
            out.scatter_(-1, idx, torch.sigmoid(vals))
            return out
        p1s = topk_sparse(p1, 4)
        p2s = topk_sparse(p2, 10)
        p3s = topk_sparse(p3, 4)
        return torch.cat([p1s, p2s, p3s], dim=-1)  # (B, 144)

# ===== 对比学习：跨形态语义不变性 =====
class ContrastiveLoss(nn.Module):
    """同状态类靠近，异类推开（跨形态）"""
    def __init__(self, temp=0.1):
        super().__init__()
        self.temp = temp
    def forward(self, z, labels):
        # z: (B, D) 归一化特征, labels: (B,)
        z = nn.functional.normalize(z, dim=-1)
        sim = torch.matmul(z, z.T) / self.temp  # (B, B)
        labels = labels.unsqueeze(0)
        mask = (labels == labels.T).float()      # 同类=1
        mask.fill_diagonal_(0)
        pos = (sim * mask).sum(dim=-1) / (mask.sum(dim=-1) + 1e-8)
        neg_mask = 1 - mask
        neg = torch.logsumexp(sim + (neg_mask * -1e9), dim=-1)
        loss = -pos + neg
        return loss.mean()

# ===== 转移算子 =====
class TransferOperator(nn.Module):
    def __init__(self, in_dim=144, hidden=128, out_dim=144):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(), nn.Linear(128, out_dim))
    def forward(self, x):
        _, h = self.gru(x)
        return self.fc(h[-1])

def make_sequences(X, y):
    N, D, T = X.shape
    Xs_all, ys_all, yclass_all = [], [], []
    for i in range(N):
        feat = X[i]
        cls = y[i]  # 序列所属状态类
        for t in range(T - SEQ_LEN - 1):
            Xs_all.append(feat[:, t:t+SEQ_LEN].T)
            ys_all.append(feat[:, t+SEQ_LEN])
            yclass_all.append(cls)
    return np.stack(Xs_all), np.stack(ys_all), np.array(yclass_all)

def main():
    # 1. 生成数据
    print("生成 Panda/Shadow 轨迹...")
    Xp, yp = generate_trajectories("panda")
    Xs, ys = generate_trajectories("shadow")
    Xp_seq, Yp_seq, yp_cls = make_sequences(Xp, yp)
    Xs_seq, Ys_seq, ys_cls = make_sequences(Xs, ys)
    print(f"Panda: {Xp_seq.shape}, Shadow: {Xs_seq.shape}")

    # 归一化
    def normalize(X):
        X = X.copy().astype(np.float32)
        for t in range(X.shape[2]):
            col = X[:, :, t]
            if col.std() > 1e-8:
                X[:, :, t] = (col - col.mean()) / col.std()
        return X
    Xp_n = normalize(Xp_seq); Xs_n = normalize(Xs_seq)

    # 2. 训练语义编码器（跨形态对比）
    print("\n=== 训练语义编码器（跨形态对比）===")
    enc = SemanticEncoder().to(DEVICE)
    opt = optim.Adam(enc.parameters(), lr=1e-3)
    crit = ContrastiveLoss(temp=0.1)
    # 标签：状态类（0/1/2），Panda+Shadow 混合对比
    X_all = np.concatenate([Xp_n.reshape(-1, 4), Xs_n.reshape(-1, 4)])  # 每帧
    # 标签：每序列一个状态类——用序列均值帧做对比样本（稳定）
    Xp_mean = Xp_n.mean(axis=1)   # (5580, 4) 每序列均值
    Xs_mean = Xs_n.mean(axis=1)   # (5580, 4)
    X_all = np.concatenate([Xp_mean, Xs_mean])
    y_all = np.concatenate([yp_cls, ys_cls])   # (11160,) 状态类标签
    print(f"对比训练样本: {X_all.shape}")

    for ep in range(EPOCHS_ENC):
        enc.train()
        idx = torch.randperm(len(X_all))[:2048]
        xb = torch.tensor(X_all[idx]).float().to(DEVICE)
        yb = torch.tensor(y_all[idx]).long().to(DEVICE)
        z = enc(xb)
        loss = crit(z, yb)
        opt.zero_grad(); loss.backward(); opt.step()
        if (ep+1) % 25 == 0:
            print(f"  enc ep{ep+1}: loss={loss.item():.4f}")

    # 3. 编码轨迹到语义空间
    def to_semantic(X_np):
        Xt = torch.tensor(X_np).float().to(DEVICE)
        B, T, D = Xt.shape
        flat = Xt.reshape(-1, D)
        with torch.no_grad():
            fp = enc(flat).reshape(B, T, N_TOTAL)
        return fp.cpu().numpy()
    print("编码到语义基元空间...")
    Xp_sem = to_semantic(Xp_n); Xs_sem = to_semantic(Xs_n)
    # 目标也用编码器
    def to_semantic_y(Y_np):
        Yt = torch.tensor(Y_np).float().to(DEVICE)
        with torch.no_grad():
            return enc(Yt).cpu().numpy()
    Yp_sem = to_semantic_y(Yp_seq); Ys_sem = to_semantic_y(Ys_seq)

    # 4. 转移算子训练
    def train_transfer(Xtr, Ytr, Xva, Yva, name):
        model = TransferOperator().to(DEVICE)
        opt = optim.Adam(model.parameters(), lr=LR)
        loss_fn = nn.MSELoss()
        ds = TensorDataset(torch.tensor(Xtr).float(), torch.tensor(Ytr).float())
        dl = DataLoader(ds, batch_size=BATCH, shuffle=True)
        best = float('inf')
        for ep in range(EPOCHS_TRANSFER):
            model.train(); tot = 0
            for xb, yb in dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward(); opt.step()
                tot += loss.item() * len(xb)
            if (ep+1) % 50 == 0:
                model.eval()
                with torch.no_grad():
                    vl = loss_fn(model(torch.tensor(Xva).float().to(DEVICE)),
                                 torch.tensor(Yva).float().to(DEVICE)).item()
                best = min(best, vl)
                print(f"  [{name}] ep{ep+1}: train={tot/len(Xtr):.6f} val={vl:.6f}")
        model.eval()
        with torch.no_grad():
            fv = loss_fn(model(torch.tensor(Xva).float().to(DEVICE)),
                         torch.tensor(Yva).float().to(DEVICE)).item()
        return min(best, fv)

    n = len(Xp_sem); perm = np.random.permutation(n); nv = int(n*0.2)
    Xtr, Ytr = Xp_sem[perm[nv:]], Yp_sem[perm[nv:]]
    Xva_p, Yva_p = Xp_sem[perm[:nv]], Yp_sem[perm[:nv]]

    print("\n=== 语义空间实验 A: Panda→Panda ===")
    val_pp = train_transfer(Xtr, Ytr, Xva_p, Yva_p, "P2P-sem")
    print("\n=== 语义空间实验 B: Panda→Shadow（跨形态）===")
    val_ps = train_transfer(Xtr, Ytr, Xs_sem, Ys_sem, "P2S-sem")
    print("\n=== 语义空间实验 C: Shadow→Shadow ===")
    n2 = len(Xs_sem); perm2 = np.random.permutation(n2); nv2 = int(n2*0.2)
    Xtr_s, Ytr_s = Xs_sem[perm2[nv2:]], Ys_sem[perm2[nv2:]]
    Xva_s, Yva_s = Xs_sem[perm2[:nv2]], Ys_sem[perm2[:nv2]]
    val_ss = train_transfer(Xtr_s, Ytr_s, Xva_s, Yva_s, "S2S-sem")

    results = {
        "A_panda2panda_sem": val_pp,
        "B_panda2shadow_sem": val_ps,
        "C_shadow2shadow_sem": val_ss,
        "cross_ratio_BA_sem": val_ps / val_pp if val_pp > 0 else -1,
        "cross_ratio_BC_sem": val_ps / val_ss if val_ss > 0 else -1,
        "ref_joint": {"BA": 3753.38, "BC": 1392.79},
        "ref_random_prim": {"BA": 14.8, "BC": 610.2},
        "conclusion": "语义编码器有效 ⟺ BC_sem << 610(随机基元) 且 << 1393(关节)"
    }
    print(f"\n=== 语义空间跨形态结果 ===")
    print(f"A: {val_pp:.6f}  B: {val_ps:.6f}  C: {val_ss:.6f}")
    print(f"跨形态代价 B/A(sem): {results['cross_ratio_BA_sem']:.1f}x (关节3753x/随机基元14.8x)")
    print(f"跨形态代价 B/C(sem): {results['cross_ratio_BC_sem']:.1f}x (关节1393x/随机基元610x)")
    os.makedirs('/home/linux/tianshu/results', exist_ok=True)
    with open('/home/linux/tianshu/results/EXP006_semantic_transfer.json', 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("✅ 已存 EXP006_semantic_transfer.json")

if __name__ == '__main__':
    main()
