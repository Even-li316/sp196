#!/usr/bin/env python3
"""
EXP-014f 分类头直接接 144 基元：监督梯度直通基元空间
=====================================================
承接 EXP-014e（PARTIAL：G1 子任务分类 0.947 过 / G2 边界跳变 0.921 未过 /
G3 转移 gain_vs_copy 1.53 过——复读机被打破但边界信号在基元空间衰减）。
014e 结论：监督信息主要在 backbone 特征（分类头直读 256 维），经冻结 xici head
投影到 144 基元后边界信号衰减；基元空间内子任务间平滑过渡。

核心假设：把子任务分类头从 256 维 backbone 特征移到 144 维基元输出（监督梯度
经冻结 xici head 直通 backbone）→ 事件信息被迫进入 144 基元空间本身 →
边界跳变出现（G2≥1.15）+ 转移 gain_vs_copy 保持 >1.5。

预注册（2026-08-29，跑前写定）：
- 数据/标签/适配层结构/损失/训练：与 EXP-014e 完全同源（48 维特征+subtask
  annotations 79 类；48→192→256 + 真 xici144 冻结头；稀疏正则+λ=1.0×CE；
  150 epoch，帧级随机 20% val 乐观上界）
- 唯一改动：分类头输入从 256 维 feat 改为 144 维基元 z（self.cls=Linear(N_TOTAL,
  n_classes)；forward 先算 z 再算 logits=cls(z)）——监督梯度直通基元
- 负结果也有意义：若 0.947 级别 acc 无法维持=冻结头投影丢失事件信息（梯度
  通路过窄），则支持"基元空间承载事件信息需训练/微调头"方向（不改真编码器
  权重纪律下，需换监督位置或加边界二分类辅助头）
- 评估（同 014e 协议）：G1 cls val acc / G2 边界跳变比≥1.15 / G3 gain_vs_copy>1.5
- 判据：G1 不过=INVALID；G2+G3 均过=POSITIVE；一过=PARTIAL；均不过=NEGATIVE
- 诚实标注：小样本（23 episodes）、48 维手造特征、帧级划分乐观上界、标 △

用法：python3 EXP014f_cls_on_primitives.py [--smoke]
环境变量：XICI_CKPT / DATA_DIR / ANN_ROOT（默认 GPU 端路径）
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xici_encoder_144 import XiciEncoder144, N_P1, N_TOTAL

SMOKE = '--smoke' in sys.argv
SEED = 42
SEQ_LEN = 16
HIDDEN = 128
GAP = 1
BATCH = 256
EPOCHS = 3 if SMOKE else 150
LR = 1e-3
LAM_CE = 1.0
FPS = 30
XICI_CKPT = os.environ.get("XICI_CKPT", "/home/linux/tianshu/models/xici144_best_95.29.pth")
DATA_DIR = Path(os.environ.get("DATA_DIR", "/home/linux/tianshu/data/egodemo_processed"))
ANN_ROOT = Path(os.environ.get("ANN_ROOT", "/home/linux/tianshu/data/egodemo_annot"))
OUT_PREFIX = "EXP014f_cls_on_primitives"

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"设备: {DEVICE} | smoke={SMOKE} | epochs={EPOCHS} | λ_ce={LAM_CE}", flush=True)


class DomainAdapter(nn.Module):
    """48维视频特征 → 256 backbone → 真Xici144头(冻结) → 144基元 + 子任务分类头"""
    def __init__(self, in_dim=48, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 192), nn.ReLU(),
            nn.Linear(192, 256), nn.ReLU(),
        )
        self.cls = nn.Linear(N_TOTAL, n_classes)
        self.xici = XiciEncoder144(in_channels=1, num_classes=4)
        ck = torch.load(XICI_CKPT, map_location='cpu')
        sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
        keep = {k: v for k, v in sd.items() if not k.startswith('classifier')}
        missing, unexpected = self.xici.load_state_dict(keep, strict=False)
        print(f"[Xici] 加载真编码器: 缺失{len(missing)} 多余{len(unexpected)} "
              f"(val_acc={ck.get('val_acc', '?')})", flush=True)
        for p in self.xici.parameters():
            p.requires_grad = False
        self.xici.eval()

    def forward(self, x):
        feat = self.net(x)
        fp = self.xici.head(feat)
        l1 = fp[:, :N_P1]
        l1s = self.xici.niche(l1)
        z = torch.cat([l1s, fp[:, N_P1:]], dim=1)
        logits = self.cls(z)
        return z, logits

    def encode(self, x):
        z, _ = self.forward(x)
        return z


class TransferGRU(nn.Module):
    def __init__(self, in_dim=144, hidden=128, out_dim=144):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True, num_layers=2)
        self.fc = nn.Sequential(nn.Linear(hidden, 192), nn.ReLU(), nn.Linear(192, out_dim))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out)


def load_episodes():
    """返回 [(task_idx, ep_idx, feats(T,48), labels(T,) 全局子任务id或-1)]"""
    episodes = []
    tasks = sorted([d for d in ANN_ROOT.iterdir() if d.is_dir()])
    task_idx = 0
    for tf in sorted(DATA_DIR.glob("*_feats.npz")):
        task_name = tf.name[:-len("_feats.npz")]
        # 对齐：ep 目录排序 = npz keys 排序（process_egodemo 同款）
        task_dir = ANN_ROOT / task_name
        eps = sorted([d for d in task_dir.iterdir() if d.is_dir()]) if task_dir.is_dir() else []
        data = np.load(tf, allow_pickle=True)
        ep_keys = sorted(data.files, key=lambda k: int(k[2:]))
        for ep_i, key in enumerate(ep_keys):
            feats = data[key].astype(np.float32)
            T = len(feats)
            labels = np.full(T, -1, dtype=np.int64)
            if ep_i < len(eps):
                ann_path = eps[ep_i] / "annotation.json"
                if ann_path.exists():
                    ann = json.load(open(ann_path, encoding="utf-8"))
                    for st_i, st in enumerate(ann.get("subtask_annotations", [])):
                        s = int(st["start_time"] * FPS)
                        e = int(st["end_time"] * FPS)
                        s, e = min(s, T - 1), min(e, T - 1)
                        if e >= s:
                            labels[s:e + 1] = task_idx * 1000 + ep_i * 10 + st_i
            episodes.append((task_idx, ep_i, feats, labels))
        task_idx += 1
    # 紧凑重编号：原始 ID=(task*1000+ep*10+st) 稀疏，映射为 0..N-1 连续类
    seen = sorted({int(l) for *_, labels in episodes for l in np.unique(labels) if l >= 0})
    remap = {old: i for i, old in enumerate(seen)}
    for i in range(len(episodes)):
        labels = episodes[i][3]
        m = labels >= 0
        labels = labels.copy()
        labels[m] = np.array([remap[int(l)] for l in labels[m]], dtype=np.int64)
        episodes[i] = (episodes[i][0], episodes[i][1], episodes[i][2], labels)
    n_cls = len(seen)
    print(f"加载 {len(episodes)} episodes / {n_cls} 子任务类", flush=True)
    return episodes, n_cls


def train_adapter(episodes, n_cls):
    Xt, yt = [], []
    for *_, feats, labels in episodes:
        m = labels >= 0
        Xt.append(feats[m])
        yt.append(labels[m])
    Xt = np.concatenate(Xt).astype(np.float32)
    yt = np.concatenate(yt).astype(np.int64)
    n = len(Xt)
    perm = np.random.permutation(n)
    nv = max(int(n * 0.2), 1)
    Xtr, Xva = Xt[perm[nv:]], Xt[perm[:nv]]
    ytr, yva = yt[perm[nv:]], yt[perm[:nv]]
    majority = float(np.bincount(yva).max() / len(yva))
    print(f"监督训练帧: {n} (tr {len(Xtr)} / va {len(Xva)}) 多数类基线={majority:.3f}", flush=True)

    adapter = DomainAdapter(48, n_cls).to(DEVICE)
    opt_a = optim.Adam(adapter.parameters(), lr=LR)
    ce = nn.CrossEntropyLoss()
    dl = DataLoader(TensorDataset(torch.tensor(Xtr).float(), torch.tensor(ytr)), batch_size=BATCH, shuffle=True)
    Xva_t = torch.tensor(Xva).float().to(DEVICE)
    yva_t = torch.tensor(yva).to(DEVICE)
    best_acc = 0.0
    for ep in range(EPOCHS):
        adapter.train()
        tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt_a.zero_grad()
            z, logits = adapter(xb)
            loss = torch.mean(torch.abs(z)) * 0.01 + torch.mean(z ** 2) * 0.1 + LAM_CE * ce(logits, yb)
            loss.backward()
            opt_a.step()
            tot += loss.item() * len(xb)
        if (ep + 1) % 25 == 0 or SMOKE:
            adapter.eval()
            with torch.no_grad():
                _, logits_va = adapter(Xva_t)
                acc = (logits_va.argmax(1) == yva_t).float().mean().item()
            best_acc = max(best_acc, acc)
            print(f"  adapt ep{ep+1}: loss={tot/len(Xtr):.4f} val_acc={acc:.3f}", flush=True)
    adapter.eval()
    with torch.no_grad():
        _, logits_va = adapter(Xva_t)
        final_acc = (logits_va.argmax(1) == yva_t).float().mean().item()
    print(f"✅ 适配层训练完: 子任务 val_acc={final_acc:.3f} (多数类基线 {majority:.3f})", flush=True)
    return adapter, final_acc, majority


def boundary_diagnosis(adapter, episodes):
    """014c 同协议：事件边界帧对 vs 普通相邻帧对 的 144 基元 L2 距离比"""
    bd_pairs, adj_pairs = [], []
    adapter.eval()
    with torch.no_grad():
        for *_, feats, labels in episodes:
            T = len(feats)
            if T < 4:
                continue
            Z = adapter.encode(torch.tensor(feats).float().to(DEVICE)).cpu().numpy()
            bd = np.where((labels[1:] != labels[:-1]) & (labels[1:] >= 0) & (labels[:-1] >= 0))[0]
            for i in bd:
                if i + 1 < T:
                    bd_pairs.append(float(np.linalg.norm(Z[i] - Z[i + 1])))
            same = np.where((labels[1:] == labels[:-1]) & (labels[1:] >= 0))[0]
            if len(same) > 200:
                same = np.random.choice(same, 200, replace=False)
            for i in same:
                adj_pairs.append(float(np.linalg.norm(Z[i] - Z[i + 1])))
    if not bd_pairs or not adj_pairs:
        return None
    bd_m, adj_m = float(np.mean(bd_pairs)), float(np.mean(adj_pairs))
    return {"boundary_pairs": len(bd_pairs), "adjacent_pairs": len(adj_pairs),
            "boundary_L2": bd_m, "adjacent_L2": adj_m, "ratio": bd_m / adj_m}


def transfer_eval(adapter, episodes):
    """014b 同协议：GRU 转移 vs copy/zero 基线（全帧率 GAP=1）"""
    X, Y = [], []
    for *_, feats, _ in episodes:
        T = len(feats)
        for t in range(T - SEQ_LEN - GAP):
            X.append(feats[t:t + SEQ_LEN])
            Y.append(feats[t + SEQ_LEN + GAP - 1])
    if not X:
        return None
    X = np.stack(X).astype(np.float32)
    Y = np.stack(Y).astype(np.float32)
    n = len(X)
    perm = np.random.permutation(n)
    nv = int(n * 0.2)
    Xtr, Xva = X[perm[nv:]], X[perm[:nv]]
    Ytr, Yva = Y[perm[nv:]], Y[perm[:nv]]
    adapter.eval()
    with torch.no_grad():
        def enc(seqs):
            flat = seqs.reshape(-1, 48)
            out = []
            for i in range(0, len(flat), 4096):
                out.append(adapter.encode(torch.tensor(flat[i:i+4096]).float().to(DEVICE)).cpu().numpy())
            return np.concatenate(out)
        Ztr = enc(Xtr).reshape(len(Xtr), SEQ_LEN, N_TOTAL)
        Zva = enc(Xva).reshape(len(Xva), SEQ_LEN, N_TOTAL)
        Ytr_sup = enc(Ytr)
        Yva_sup = enc(Yva)
    Ztr_t = torch.tensor(Ztr).float()
    Ytr_t = torch.tensor(Ytr_sup).float()
    Zva_t = torch.tensor(Zva).float().to(DEVICE)
    Yva_t = torch.tensor(Yva_sup).float().to(DEVICE)

    model = TransferGRU().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    dl = DataLoader(TensorDataset(Ztr_t, Ytr_t), batch_size=BATCH, shuffle=True)
    best = float('inf')
    for ep in range(EPOCHS):
        model.train()
        tot = 0
        for zb, yb in dl:
            zb, yb = zb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            pred = model(zb)[:, -1]
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(zb)
        if (ep + 1) % 25 == 0 or SMOKE:
            model.eval()
            with torch.no_grad():
                vl = loss_fn(model(Zva_t)[:, -1], Yva_t).item()
            best = min(best, vl)
            print(f"  transfer ep{ep+1}: loss={tot/len(Ztr):.6f} val={vl:.6f}", flush=True)
    model.eval()
    with torch.no_grad():
        final_loss = loss_fn(model(Zva_t)[:, -1], Yva_t).item()
        zero_loss = loss_fn(torch.zeros_like(Yva_t), Yva_t).item()
        copy_loss = loss_fn(Zva_t[:, -1, :], Yva_t).item()
    return {"transfer_val_loss": float(final_loss), "zero_baseline_loss": float(zero_loss),
            "copy_baseline_loss": float(copy_loss),
            "improvement_vs_copy": float(copy_loss / (final_loss + 1e-9)),
            "improvement_vs_zero": float(zero_loss / (final_loss + 1e-9))}


def main():
    episodes, n_cls = load_episodes()
    if n_cls < 2:
        print("❌ 子任务类 <2，无监督信号")
        return
    adapter, cls_acc, majority = train_adapter(episodes, n_cls)
    bd = boundary_diagnosis(adapter, episodes)
    print(f"边界跳变: {bd}", flush=True)
    tr = transfer_eval(adapter, episodes)
    print(f"转移: {tr}", flush=True)

    g1 = cls_acc >= max(majority + 0.10, 0.35)
    g2 = bd is not None and bd["ratio"] >= 1.15
    g3 = tr is not None and tr["improvement_vs_copy"] > 1.5
    verdict = "POSITIVE" if (g2 and g3) else ("PARTIAL" if (g2 or g3) else "NEGATIVE")
    if not g1:
        verdict = "INVALID(监督没学进表示)"
    results = {
        "task": "EXP-014f 分类头直接接144基元(监督梯度直通)",
        "smoke": SMOKE, "device": DEVICE, "n_episodes": len(episodes), "n_classes": n_cls,
        "cls_val_acc": cls_acc, "majority_baseline": majority, "G1": bool(g1),
        "boundary": bd, "G2": bool(g2), "transfer": tr, "G3": bool(g3),
        "verdict": verdict,
        "note": "帧级随机划分=相邻帧强相关 val 乐观上界；48维手造特征；23 episodes 小样本；标 △",
    }
    out_path = f"/home/linux/tianshu/results/{OUT_PREFIX}{'_smoke' if SMOKE else ''}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✅ EXP-014f 完成: {out_path}\nverdict={verdict}", flush=True)


if __name__ == "__main__":
    main()
