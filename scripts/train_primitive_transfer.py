#!/usr/bin/env python3
"""
EXP-005 基元层跨形态状态转移（GPU 版）
========================================
核心问题：在"基元指纹空间"（144维，编码器输出）上做状态转移，
能否跨形态泛化？（关节层 EXP-004 已证不能：跨形态代价 1393-3753x）

方法：
1. Panda/Shadow 单关节轨迹 → 状态序列（4维特征 × 64步）
2. 用 144 基元编码器把状态特征"升维"到基元空间（借用 XiciEncoder 的 head 结构）
   —— 简化：用小型 MLP 把 4 维状态 → 144 维基元指纹（保留稀疏性约束）
3. 在 144 维基元空间训练 GRU 转移算子：Panda 训练 → Shadow 零样本测试
4. 对照：关节空间（EXP-004 结果） vs 基元空间（本实验）

判定：若基元空间跨形态代价 << 关节空间（1393x）→ 基元是跨形态公共语言 ✅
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
BATCH = 128
EPOCHS = 200
LR = 1e-3
N_SAMPLES = 60
T_STEPS = 64
N_PRIM = 144  # 基元空间维度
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
    for _ in range(N_SAMPLES):  # 静止
        mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
        for _ in range(100): mujoco.mj_step(m, d)
        Xs.append(joint_feats(d, m, jidx)); ys.append(0)
    for i in range(N_SAMPLES):  # 慢速
        mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
        amp = 0.15 + 0.1 * (i % 3)
        for s in range(100):
            d.ctrl[jidx] = amp * np.sin(2 * np.pi * 0.5 * s / 240.0)
            mujoco.mj_step(m, d)
        Xs.append(joint_feats(d, m, jidx)); ys.append(1)
    for i in range(N_SAMPLES):  # 快速
        mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
        amp = 0.4 + 0.2 * (i % 3)
        for s in range(100):
            d.ctrl[jidx] = amp * np.sin(2 * np.pi * 2.0 * s / 240.0)
            mujoco.mj_step(m, d)
        Xs.append(joint_feats(d, m, jidx)); ys.append(2)
    return np.stack(Xs), np.array(ys)

# ===== 基元编码器：4维状态 → 144维基元指纹 =====
class PrimitiveEncoder(nn.Module):
    """把原始状态特征映射到144维基元空间（含稀疏约束）"""
    def __init__(self, in_dim=4, out_dim=N_PRIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, out_dim))
        self.softmax_l1 = nn.Softmax(dim=-1)  # L1 稀疏
    def forward(self, x):
        z = self.net(x)
        # 分段稀疏：前12维做softmax（原子基元互斥），其余保持
        out = torch.cat([self.softmax_l1(z[:, :12]), torch.sigmoid(z[:, 12:])], dim=1)
        return out

class TransferOperator(nn.Module):
    def __init__(self, in_dim=N_PRIM, hidden=128, out_dim=N_PRIM):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(), nn.Linear(128, out_dim))
    def forward(self, x):
        _, h = self.gru(x)
        return self.fc(h[-1])

def make_sequences(X, y):
    N, D, T = X.shape
    Xs_all, ys_all = [], []
    for i in range(N):
        feat = X[i]
        for t in range(T - SEQ_LEN - 1):
            Xs_all.append(feat[:, t:t+SEQ_LEN].T)
            ys_all.append(feat[:, t+SEQ_LEN])
    return np.stack(Xs_all), np.stack(ys_all)

def run_transfer_in_primitive_space(tag):
    """在基元空间做跨形态转移"""
    # 生成数据
    print(f"生成 {tag} 轨迹...")
    Xp, yp = generate_trajectories("panda")
    Xs, ys = generate_trajectories("shadow")
    Xp_seq, Yp_seq = make_sequences(Xp, yp)
    Xs_seq, Ys_seq = make_sequences(Xs, ys)
    print(f"Panda: {Xp_seq.shape}, Shadow: {Xs_seq.shape}")

    # 编码器（把原始状态映射到基元空间；用"确定性稀疏编码"而非学习——聚焦转移本身）
    # 方法：状态特征 → 随机投影 → 分段 softmax（12 原子互斥）+ sigmoid（其余）——保证基元空间结构
    enc = PrimitiveEncoder().to(DEVICE)
    with torch.no_grad():
        # 初始化固定随机权重（不训练编码器，保持可复现）
        for p in enc.parameters():
            p.uniform_(-0.1, 0.1)

    # 把轨迹编码到基元空间（直接用当前编码器，不做自重建训练）
    def to_primitive(X_np):
        Xt = torch.tensor(X_np).float().to(DEVICE)
        B, T, D = Xt.shape
        flat = Xt.reshape(-1, D)
        with torch.no_grad():
            fp = enc(flat).reshape(B, T, N_PRIM)
        return fp.cpu().numpy()

    # 归一化原始特征（逐通道）
    def normalize(X):
        X = X.copy().astype(np.float32)
        for t in range(X.shape[2]):
            col = X[:, :, t]
            if col.std() > 1e-8:
                X[:, :, t] = (col - col.mean()) / col.std()
        return X
    Xp_n = normalize(Xp_seq); Xs_n = normalize(Xs_seq)

    # 目标 Y（下一时刻状态）也编码到基元空间（144维）
    def to_primitive_single(Y_np):
        Yt = torch.tensor(Y_np).float().to(DEVICE)
        with torch.no_grad():
            fp = enc(Yt)
        return fp.cpu().numpy()
    Yp_prim = to_primitive_single(Yp_seq)
    Ys_prim = to_primitive_single(Ys_seq)
    print(f"目标编码: Yp {Yp_prim.shape}, Ys {Ys_prim.shape}")

    print("编码到基元空间...")
    Xp_prim = to_primitive(Xp_n); Xs_prim = to_primitive(Xs_n)
    print(f"基元空间: Panda {Xp_prim.shape}, Shadow {Xs_prim.shape}")

    # 转移算子训练（基元空间）
    def train_transfer(Xtr, Ytr, Xva, Yva, name):
        model = TransferOperator().to(DEVICE)
        opt = optim.Adam(model.parameters(), lr=LR)
        loss_fn = nn.MSELoss()
        ds = TensorDataset(torch.tensor(Xtr).float(), torch.tensor(Ytr).float())
        dl = DataLoader(ds, batch_size=BATCH, shuffle=True)
        best = float('inf')
        for ep in range(EPOCHS):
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

    # 划分
    n = len(Xp_prim); perm = np.random.permutation(n); nv = int(n*0.2)
    Xtr, Ytr = Xp_prim[perm[nv:]], Yp_prim[perm[nv:]]
    Xva_p, Yva_p = Xp_prim[perm[:nv]], Yp_prim[perm[:nv]]

    print("\n=== 基元空间实验 A: Panda→Panda ===")
    val_pp = train_transfer(Xtr, Ytr, Xva_p, Yva_p, "P2P-prim")
    print("\n=== 基元空间实验 B: Panda→Shadow（跨形态）===")
    val_ps = train_transfer(Xtr, Ytr, Xs_prim, Ys_prim, "P2S-prim")
    print("\n=== 基元空间实验 C: Shadow→Shadow ===")
    n2 = len(Xs_prim); perm2 = np.random.permutation(n2); nv2 = int(n2*0.2)
    Xtr_s, Ytr_s = Xs_prim[perm2[nv2:]], Ys_prim[perm2[nv2:]]
    Xva_s, Yva_s = Xs_prim[perm2[:nv2]], Ys_prim[perm2[:nv2]]
    val_ss = train_transfer(Xtr_s, Ytr_s, Xva_s, Yva_s, "S2S-prim")

    # 对照关节空间（EXP-004）：B/A = 3753x, B/C = 1393x
    results = {
        "A_panda2panda_prim": val_pp,
        "B_panda2shadow_prim": val_ps,
        "C_shadow2shadow_prim": val_ss,
        "cross_ratio_BA_prim": val_ps / val_pp if val_pp > 0 else -1,
        "cross_ratio_BC_prim": val_ps / val_ss if val_ss > 0 else -1,
        "joint_space_ref": {"BA": 3753.38, "BC": 1392.79},
        "conclusion": "若 prim 空间跨形态代价 << 关节空间(1393x/3753x) → 基元=跨形态公共语言成立"
    }
    print(f"\n=== 基元空间跨形态结果 ===")
    print(f"A: {val_pp:.6f}  B: {val_ps:.6f}  C: {val_ss:.6f}")
    print(f"跨形态代价 B/A(prim): {results['cross_ratio_BA_prim']:.1f}x (关节层3753x)")
    print(f"跨形态代价 B/C(prim): {results['cross_ratio_BC_prim']:.1f}x (关节层1393x)")
    os.makedirs('/home/linux/tianshu/results', exist_ok=True)
    with open('/home/linux/tianshu/results/EXP005_primitive_transfer.json', 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("✅ 已存 EXP005_primitive_transfer.json")

if __name__ == '__main__':
    run_transfer_in_primitive_space("EXP-005")
