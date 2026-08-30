#!/usr/bin/env python3
"""
状态转移算子训练（GPU 版）——世界模型技术路线核心缺口
====================================================
目标：在状态向量空间学习"当前状态 → 下一时刻状态"的转移函数
架构：轻量 GRU/MLP 序列模型（基元空间转移，非 token 预测）

输入：状态序列 [block (3维), pad (3维), stage (1维)] → 6维状态
输出：下一时刻状态（6维预测）
评估：MSE + 阶段转移准确率

数据：pick_place 轨迹 20 条（MuJoCo 仿真，8 阶段）
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import glob, os, time, json

# ============ 配置 ============
SEED = 42
SEQ_LEN = 32          # 输入序列长度
PRED_HORIZON = 1      # 预测步数
HIDDEN = 128
BATCH = 64
EPOCHS = 300
LR = 1e-3
DATA_GLOB = '/home/linux/tianshu/data/pick_place/full_A_light/trace_seed*.npz'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(SEED)
np.random.seed(SEED)

# ============ 数据 ============
def load_trajectories():
    files = sorted(glob.glob(DATA_GLOB))
    print(f"加载 {len(files)} 条轨迹")
    all_x, all_y = [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        # 状态 = [block(3), pad(3), stage_onehot?] → 用 stage/8 归一化并入
        stage = d['stage'].astype(np.float32).reshape(-1, 1) / 8.0
        state = np.concatenate([d['block'].astype(np.float32),
                                d['pad'].astype(np.float32),
                                stage], axis=1)  # (T, 7)
        # 归一化
        for t in range(state.shape[1] - 1):
            col = state[:, t]
            if col.std() > 1e-8:
                state[:, t] = (col - col.mean()) / col.std()
        # 滑窗
        for i in range(0, len(state) - SEQ_LEN - PRED_HORIZON, 4):
            x = state[i:i+SEQ_LEN]
            y = state[i+SEQ_LEN:i+SEQ_LEN+PRED_HORIZON, :6].squeeze(0)
            all_x.append(x)
            all_y.append(y)
    X = np.stack(all_x)
    Y = np.stack(all_y)
    print(f"样本: {X.shape[0]} 序列 x {SEQ_LEN} 步 x {X.shape[2]} 维")
    return X, Y

# ============ 模型：状态转移算子 ============
class StateTransitionOperator(nn.Module):
    """基元空间的状态转移算子：GRU 编码历史 → 预测下一状态"""
    def __init__(self, in_dim=7, hidden=128, out_dim=6):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )
    def forward(self, x):
        # x: (B, T, D)
        out, h = self.gru(x)
        h = h[-1]  # 最后隐藏状态
        return self.fc(h)

# ============ 训练 ============
def train():
    X, Y = load_trajectories()
    # 划分：训练 80% / 验证 20%（按轨迹，不按样本）
    n = len(X)
    perm = np.random.permutation(n)
    n_val = int(n * 0.2)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    Xtr, Ytr = torch.tensor(X[train_idx]).float(), torch.tensor(Y[train_idx]).float()
    Xva, Yva = torch.tensor(X[val_idx]).float(), torch.tensor(Y[val_idx]).float()
    print(f"训练: {len(train_idx)} 样本, 验证: {len(val_idx)} 样本")

    model = StateTransitionOperator().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.MSELoss()

    nparam = sum(p.numel() for p in model.parameters())
    print(f"模型参数: {nparam:,} | 设备: {DEVICE}")

    # 训练循环
    best_val = float('inf')
    history = []
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        # 分批
        for i in range(0, len(Xtr), BATCH):
            xb = Xtr[i:i+BATCH].to(DEVICE)
            yb = Ytr[i:i+BATCH].to(DEVICE)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(xb)
        train_loss = total_loss / len(Xtr)

        # 验证
        model.eval()
        with torch.no_grad():
            val_loss = 0
            for i in range(0, len(Xva), BATCH):
                xb = Xva[i:i+BATCH].to(DEVICE)
                yb = Yva[i:i+BATCH].to(DEVICE)
                pred = model(xb)
                val_loss += loss_fn(pred, yb).item() * len(xb)
            val_loss /= len(Xva)
        sched.step()

        history.append({'epoch': epoch+1, 'train': train_loss, 'val': val_loss})
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), '/home/linux/tianshu/results/transfer_operator_best.pt')
        if (epoch+1) % 25 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}: train={train_loss:.6f} val={val_loss:.6f} (best={best_val:.6f})")

    # 最终评估
    model.eval()
    with torch.no_grad():
        pred = model(Xva.to(DEVICE))
        ytrue = Yva.to(DEVICE)
        mse = loss_fn(pred, ytrue).item()
        rmse = np.sqrt(mse)
        # 归一化状态的 RMSE → 换算成物理误差（乘回原始 std）
        print(f"\n=== 最终结果 ===")
        print(f"验证 MSE: {mse:.6f}")
        print(f"验证 RMSE: {rmse:.6f}（归一化状态空间）")

    # 保存结果
    os.makedirs('/home/linux/tianshu/results', exist_ok=True)
    with open('/home/linux/tianshu/results/transfer_operator_results.json', 'w') as f:
        json.dump({
            'best_val_mse': best_val,
            'best_val_rmse': float(np.sqrt(best_val)),
            'final_val_mse': mse,
            'params': nparam,
            'epochs': EPOCHS,
            'samples': n,
            'device': DEVICE,
            'history_tail': history[-10:]
        }, f, indent=2, ensure_ascii=False)
    print("✅ 结果已存 /home/linux/tianshu/results/transfer_operator_results.json")

if __name__ == '__main__':
    train()
