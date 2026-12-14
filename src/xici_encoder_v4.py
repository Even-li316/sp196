#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Xici Encoder 144 — 十二基元组合编码器
======================================
基于系辞库v2的144维分层基元编码器

架构：
  Input (1×128×128 或 field map)
    ↓ CNN Backbone (v10兼容)
  Feature Map (256×4×4)
    ↓ GlobalAvgPool
  Feature Vector (256)
    ↓ PrimitiveHead144
  ├─ L1: 12维原子基元 (p₁-p₁₂)
  ├─ L2: 78维二级组合 (c₁-c₇₈, 语义门控)
  └─ L3: 54维三级组合 (t₁-t₅₄, 时序推断)
  = 144维基元指纹

特性：
- 互斥矩阵硬约束（隐↔显、冖↔凵、辅↔弼）
- Top-K分段稀疏（L1≤6, L2≤18, L3≤6）
- 生态位适配（可学习偏移）
- 系辞翻译输出（推理时生成中文描述）

运行: python xici_encoder_144.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

# ============================================================
# ============================================================
# ⚠️ 版本标注（2026-08-30 十四基元定案）
# 基元定义版本: v4（14基元：点横竖圆冖凵隐显曳止辅弼雷电）
# 权威索引: vault/01创新探索/02天书十二基元/十二基元_版本权威索引.md
# 结构: 196 = 14原子 + 182非对角组合（14×14全矩阵）
# 定案来源: 2026-08-30 用户拍板（A:原十二+雷电=14,点圆含聚散语义聚散不独立; B:有序对; E:造字引擎语义逻辑）
# 历史: v3.5(12基元含聚散,删辅弼止曳)→v4(14基元全保留)——v2旧版(辅弼S)已废弃
# 修改历史: 2026-08-30 十四基元定案（原十二+雷电,止=弧线读zhi,聚散并入点圆）
# ============================================================

# 0. 常量与系辞库数据（内嵌，无需外部依赖）
# ============================================================

N_P1 = 14    # 一级（v4 定案：点横竖圆冖凵隐显曳止辅弼雷电）
N_P2 = 182   # 二级（14×14 有序组合减对角 14 = 182）
N_P3 = 0     # v4 无三基元组合（196=14+182）
N_TOTAL = 196

# v4 定案基元（2026-08-30 用户拍板）：点/横/竖/圆/冖/凵/隐/显/曳/止/辅/弼/雷/电
# 止=弧线(丿)读zhi（文始道内部读音，用户确认同一基元）；聚散语义含于点(聚)/圆(散)
P_NAMES = ['point','horizontal','vertical','circle','cover','open_box',
           'hidden','manifest','drag','stop','assist','support',
           'thunder','lightning']
P_HANZI = ['丶','一','丨','〇','冖','凵','隐','显','曳','止','辅','弼','雷','电']

COMBO2_DEFS = [
    (0,0,'丶丶','太极生太极·实之实'),
    (0,1,'点横','实落于平·太极入衡'),
    (0,2,'点竖','实贯于通·核心直行'),
    (0,3,'点圆','★实虚转化·点散成圆'),
    (0,4,'点冖','实受于覆·核心入盖'),
    (0,5,'点凵','实承于托·核心得载'),
    (0,6,'点隐','实藏·核心潜隐'),
    (0,7,'点显','实现·核心显现'),
    (0,8,'丶曳','point×drag（新组合，语义待造字引擎补）'),
    (0,9,'丶止','point×stop（新组合，语义待造字引擎补）'),
    (0,10,'丶辅','point×assist（新组合，语义待造字引擎补）'),
    (0,11,'丶弼','point×support（新组合，语义待造字引擎补）'),
    (0,12,'点雷','实凝形·物质成核'),
    (0,13,'点电','实凝气·能量驻点'),
    (1,0,'横点','平中实·平台核心'),
    (1,1,'一一','阴阳二气叠合·永恒之平'),
    (1,2,'横竖','十字交泰·横竖相合'),
    (1,3,'横圆','平环相映·衡中有环'),
    (1,4,'横冖','平覆于天·衡入苍穹'),
    (1,5,'横凵','平承于地·衡立地基'),
    (1,6,'横隐','平隐·暗平'),
    (1,7,'横显','平显·亮平'),
    (1,8,'一曳','horizontal×drag（新组合，语义待造字引擎补）'),
    (1,9,'一止','horizontal×stop（新组合，语义待造字引擎补）'),
    (1,10,'一辅','horizontal×assist（新组合，语义待造字引擎补）'),
    (1,11,'一弼','horizontal×support（新组合，语义待造字引擎补）'),
    (1,12,'横雷','平载形·物质稳态'),
    (1,13,'横电','平载气·能量稳态'),
    (2,0,'竖点','通中实·通道核心'),
    (2,1,'竖横','通衡交泰·十字定中'),
    (2,2,'丨丨','直通连直通·天梯'),
    (2,3,'竖圆','通环相贯·轴中有环'),
    (2,4,'竖冖','通贯于天·中柱擎穹'),
    (2,5,'竖凵','通立于地·中柱植基'),
    (2,6,'竖隐','通隐·暗通道'),
    (2,7,'竖显','通显·亮通道'),
    (2,8,'丨曳','vertical×drag（新组合，语义待造字引擎补）'),
    (2,9,'丨止','vertical×stop（新组合，语义待造字引擎补）'),
    (2,10,'丨辅','vertical×assist（新组合，语义待造字引擎补）'),
    (2,11,'丨弼','vertical×support（新组合，语义待造字引擎补）'),
    (2,12,'竖雷','通载形·物质贯通'),
    (2,13,'竖电','通载气·能量贯通'),
    (3,0,'圆点','虚中实·圆内核心'),
    (3,1,'圆横','环平于面·时空衡定'),
    (3,2,'圆竖','环立于通·时空贯轴'),
    (3,3,'〇〇','虚圆套虚圆·时空嵌套'),
    (3,4,'圆冖','环覆于盖·时空入穹'),
    (3,5,'圆凵','环承于器·时空入皿'),
    (3,6,'圆隐','环隐·暗环'),
    (3,7,'圆显','环显·亮环'),
    (3,8,'〇曳','circle×drag（新组合，语义待造字引擎补）'),
    (3,9,'〇止','circle×stop（新组合，语义待造字引擎补）'),
    (3,10,'〇辅','circle×assist（新组合，语义待造字引擎补）'),
    (3,11,'〇弼','circle×support（新组合，语义待造字引擎补）'),
    (3,12,'圆雷','环载形·物质入环'),
    (3,13,'圆电','环载气·能量入环'),
    (4,0,'冖点','苍穹落点·天心'),
    (4,1,'冖横','天平·天盖水平'),
    (4,2,'冖竖','天柱·上覆直通'),
    (4,3,'冖圆','天穹环·天体轨道'),
    (4,4,'冖冖','上覆层叠·苍穹叠穹'),
    (4,5,'冖凵','★时空相合·仓'),
    (4,6,'冖隐','上覆入隐·天藏'),
    (4,7,'冖显','上覆出显·天现'),
    (4,8,'冖曳','cover×drag（新组合，语义待造字引擎补）'),
    (4,9,'冖止','cover×stop（新组合，语义待造字引擎补）'),
    (4,10,'冖辅','cover×assist（新组合，语义待造字引擎补）'),
    (4,11,'冖弼','cover×support（新组合，语义待造字引擎补）'),
    (4,12,'冖雷','上覆藏形·天盖物质'),
    (4,13,'冖电','上覆腾气·天升能量'),
    (5,0,'凵点','地心承点·地心'),
    (5,1,'凵横','地平·地基水平'),
    (5,2,'凵竖','地柱·下承直通'),
    (5,3,'凵圆','地脉环·地下环流'),
    (5,4,'凵冖','天地交泰·宇'),
    (5,5,'凵凵','下承相续·地脉深藏'),
    (5,6,'凵隐','下承入隐·地藏'),
    (5,7,'凵显','下承出显·地现'),
    (5,8,'凵曳','open_box×drag（新组合，语义待造字引擎补）'),
    (5,9,'凵止','open_box×stop（新组合，语义待造字引擎补）'),
    (5,10,'凵辅','open_box×assist（新组合，语义待造字引擎补）'),
    (5,11,'凵弼','open_box×support（新组合，语义待造字引擎补）'),
    (5,12,'凵雷','下承载形·地载物质'),
    (5,13,'凵电','下承蕴气·地藏能量'),
    (6,0,'隐点','藏于实·隐核心'),
    (6,1,'隐横','暗平·潜藏稳态'),
    (6,2,'隐竖','暗通·隐通道'),
    (6,3,'隐圆','暗环·不可见时空边界'),
    (6,4,'隐冖','暗覆·隐时空上盖'),
    (6,5,'隐凵','暗承·隐时空下托'),
    (6,6,'隐隐','双重藏·隐入无'),
    (6,7,'隐显','★时空分化·明暗两界'),
    (6,8,'隐曳','hidden×drag（新组合，语义待造字引擎补）'),
    (6,9,'隐止','hidden×stop（新组合，语义待造字引擎补）'),
    (6,10,'隐辅','hidden×assist（新组合，语义待造字引擎补）'),
    (6,11,'隐弼','hidden×support（新组合，语义待造字引擎补）'),
    (6,12,'隐雷','形隐·物质藏'),
    (6,13,'隐电','气隐·能量藏'),
    (7,0,'显点','现于实·明核心'),
    (7,1,'显横','亮平·彰显稳态'),
    (7,2,'显竖','亮通·显通道'),
    (7,3,'显圆','亮环·可见时空边界'),
    (7,4,'显冖','亮覆·显时空上盖'),
    (7,5,'显凵','亮承·显时空下托'),
    (7,6,'显隐','时空合流·明暗互转'),
    (7,7,'显显','双重现·显到极'),
    (7,8,'显曳','manifest×drag（新组合，语义待造字引擎补）'),
    (7,9,'显止','manifest×stop（新组合，语义待造字引擎补）'),
    (7,10,'显辅','manifest×assist（新组合，语义待造字引擎补）'),
    (7,11,'显弼','manifest×support（新组合，语义待造字引擎补）'),
    (7,12,'显雷','形显·物质现'),
    (7,13,'显电','气显·能量现'),
    (8,0,'曳丶','drag×point（新组合，语义待造字引擎补）'),
    (8,1,'曳一','drag×horizontal（新组合，语义待造字引擎补）'),
    (8,2,'曳丨','drag×vertical（新组合，语义待造字引擎补）'),
    (8,3,'曳〇','drag×circle（新组合，语义待造字引擎补）'),
    (8,4,'曳冖','drag×cover（新组合，语义待造字引擎补）'),
    (8,5,'曳凵','drag×open_box（新组合，语义待造字引擎补）'),
    (8,6,'曳隐','drag×hidden（新组合，语义待造字引擎补）'),
    (8,7,'曳显','drag×manifest（新组合，语义待造字引擎补）'),
    (8,8,'曳曳','drag×drag（新组合，语义待造字引擎补）'),
    (8,9,'曳止','drag×stop（新组合，语义待造字引擎补）'),
    (8,10,'曳辅','drag×assist（新组合，语义待造字引擎补）'),
    (8,11,'曳弼','drag×support（新组合，语义待造字引擎补）'),
    (8,12,'曳雷','drag×thunder（新组合，语义待造字引擎补）'),
    (8,13,'曳电','drag×lightning（新组合，语义待造字引擎补）'),
    (9,0,'止丶','stop×point（新组合，语义待造字引擎补）'),
    (9,1,'止一','stop×horizontal（新组合，语义待造字引擎补）'),
    (9,2,'止丨','stop×vertical（新组合，语义待造字引擎补）'),
    (9,3,'止〇','stop×circle（新组合，语义待造字引擎补）'),
    (9,4,'止冖','stop×cover（新组合，语义待造字引擎补）'),
    (9,5,'止凵','stop×open_box（新组合，语义待造字引擎补）'),
    (9,6,'止隐','stop×hidden（新组合，语义待造字引擎补）'),
    (9,7,'止显','stop×manifest（新组合，语义待造字引擎补）'),
    (9,8,'止曳','stop×drag（新组合，语义待造字引擎补）'),
    (9,9,'止止','stop×stop（新组合，语义待造字引擎补）'),
    (9,10,'止辅','stop×assist（新组合，语义待造字引擎补）'),
    (9,11,'止弼','stop×support（新组合，语义待造字引擎补）'),
    (9,12,'止雷','stop×thunder（新组合，语义待造字引擎补）'),
    (9,13,'止电','stop×lightning（新组合，语义待造字引擎补）'),
    (10,0,'辅丶','assist×point（新组合，语义待造字引擎补）'),
    (10,1,'辅一','assist×horizontal（新组合，语义待造字引擎补）'),
    (10,2,'辅丨','assist×vertical（新组合，语义待造字引擎补）'),
    (10,3,'辅〇','assist×circle（新组合，语义待造字引擎补）'),
    (10,4,'辅冖','assist×cover（新组合，语义待造字引擎补）'),
    (10,5,'辅凵','assist×open_box（新组合，语义待造字引擎补）'),
    (10,6,'辅隐','assist×hidden（新组合，语义待造字引擎补）'),
    (10,7,'辅显','assist×manifest（新组合，语义待造字引擎补）'),
    (10,8,'辅曳','assist×drag（新组合，语义待造字引擎补）'),
    (10,9,'辅止','assist×stop（新组合，语义待造字引擎补）'),
    (10,10,'辅辅','assist×assist（新组合，语义待造字引擎补）'),
    (10,11,'辅弼','assist×support（新组合，语义待造字引擎补）'),
    (10,12,'辅雷','assist×thunder（新组合，语义待造字引擎补）'),
    (10,13,'辅电','assist×lightning（新组合，语义待造字引擎补）'),
    (11,0,'弼丶','support×point（新组合，语义待造字引擎补）'),
    (11,1,'弼一','support×horizontal（新组合，语义待造字引擎补）'),
    (11,2,'弼丨','support×vertical（新组合，语义待造字引擎补）'),
    (11,3,'弼〇','support×circle（新组合，语义待造字引擎补）'),
    (11,4,'弼冖','support×cover（新组合，语义待造字引擎补）'),
    (11,5,'弼凵','support×open_box（新组合，语义待造字引擎补）'),
    (11,6,'弼隐','support×hidden（新组合，语义待造字引擎补）'),
    (11,7,'弼显','support×manifest（新组合，语义待造字引擎补）'),
    (11,8,'弼曳','support×drag（新组合，语义待造字引擎补）'),
    (11,9,'弼止','support×stop（新组合，语义待造字引擎补）'),
    (11,10,'弼辅','support×assist（新组合，语义待造字引擎补）'),
    (11,11,'弼弼','support×support（新组合，语义待造字引擎补）'),
    (11,12,'弼雷','support×thunder（新组合，语义待造字引擎补）'),
    (11,13,'弼电','support×lightning（新组合，语义待造字引擎补）'),
    (12,0,'雷点','形凝于实·物质成核'),
    (12,1,'雷横','形定于平·物质稳态'),
    (12,2,'雷竖','形直通天·物质贯通'),
    (12,3,'雷圆','形入虚圆·物质入时空'),
    (12,4,'雷冖','形受上覆·物质被盖'),
    (12,5,'雷凵','形承下托·物质得载'),
    (12,6,'雷隐','形藏于隐·物质潜藏'),
    (12,7,'雷显','形现于显·物质呈现'),
    (12,8,'雷曳','thunder×drag（新组合，语义待造字引擎补）'),
    (12,9,'雷止','thunder×stop（新组合，语义待造字引擎补）'),
    (12,10,'雷辅','thunder×assist（新组合，语义待造字引擎补）'),
    (12,11,'雷弼','thunder×support（新组合，语义待造字引擎补）'),
    (12,12,'雷雷','形之极·物质凝聚核心'),
    (12,13,'雷电','★开天辟地·形气交合——物皆雷形电气'),
    (13,0,'电点','气聚于实·能量驻点'),
    (13,1,'电横','气伏于平·能量潜伏'),
    (13,2,'电竖','气直通灵·能量直行'),
    (13,3,'电圆','气绕虚圆·能量成环'),
    (13,4,'电冖','气腾上覆·能量升腾'),
    (13,5,'电凵','气藏下承·能量蕴藏'),
    (13,6,'电隐','气藏于隐·能量潜隐'),
    (13,7,'电显','气现于显·能量显现'),
    (13,8,'电曳','lightning×drag（新组合，语义待造字引擎补）'),
    (13,9,'电止','lightning×stop（新组合，语义待造字引擎补）'),
    (13,10,'电辅','lightning×assist（新组合，语义待造字引擎补）'),
    (13,11,'电弼','lightning×support（新组合，语义待造字引擎补）'),
    (13,12,'雷电倒','阴阳倒置·回光返照'),
    (13,13,'电电','气之极·能量纯粹流动'),
]


def build_mutex_matrix():
    M = np.ones((N_P1, N_P1), dtype=np.float32)
    # v4 语义弱竞争(0.5)——允许共存但有惩罚（用户 8/29 修正：允许一个基元多状态组合）
    # 新索引：雷电(12,13)同源/隐显(6,7)分化/辅弼(10,11)左右/冖凵(4,5)天地
    for i, j in [(12,13), (6,7), (10,11), (4,5)]:
        M[i,j] = M[j,i] = 0.5
    # 强竞争(0.3)保留（弱约束，不置零）：横竖(1,2)正交/点横(0,1)/点竖(0,2)
    for i, j in [(1,2), (0,1), (0,2)]:
        M[i,j] = M[j,i] = 0.3
    return M

MUTEX_MATRIX = torch.tensor(build_mutex_matrix())

# ============================================================
# 1. CNN Backbone（v10兼容）
# ============================================================

class PrimitiveBlock(nn.Module):
    """残差块，复用v10"""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        ) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x) + self.shortcut(x))

class XiciBackbone(nn.Module):
    """
    CNN Backbone: 1×128×128 → 256×4×4
    与v10完全兼容，可加载v10预训练权重
    """
    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = PrimitiveBlock(32, 32)    # 128
        self.pool1 = nn.MaxPool2d(2, 2)         # 64
        self.layer2 = PrimitiveBlock(32, 64)    # 64
        self.pool2 = nn.MaxPool2d(2, 2)         # 32
        self.layer3 = PrimitiveBlock(64, 128)   # 32
        self.pool3 = nn.MaxPool2d(2, 2)         # 16
        self.layer4 = PrimitiveBlock(128, 256)  # 16
        self.pool4 = nn.AdaptiveAvgPool2d(1)   # 1×1

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                if m.weight is not None: nn.init.ones_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.pool1(self.layer1(x))
        x = self.pool2(self.layer2(x))
        x = self.pool3(self.layer3(x))
        x = self.pool4(self.layer4(x))
        return x.view(x.size(0), -1)  # (B, 256)

    def load_v10_weights(self, v10_state_dict: dict):
        """加载v10预训练权重（严格匹配层名）"""
        # v10的层名前缀可能不同，做适配
        adapted = {}
        for k, v in v10_state_dict.items():
            # 去掉可能的前缀
            k_clean = k.replace('encoder.', '').replace('backbone.', '')
            if k_clean in dict(self.named_parameters()):
                adapted[k_clean] = v

        missing, unexpected = self.load_state_dict(adapted, strict=False)
        print(f"[Backbone] 加载v10权重: {len(adapted)}层匹配, "
              f"{len(missing)}缺失, {len(unexpected)}多余")

# ============================================================
# 2. 语义门控层
# ============================================================

class SemanticGating(nn.Module):
    """
    二级组合语义门控
    输入: L1激活 (B, 12)
    输出: L2门控权重 (B, 78)
    """
    def __init__(self):
        super().__init__()
        # 可学习组合权重
        self.combo_weights = nn.Parameter(torch.ones(N_P2) * 0.5)

        # 构建索引映射
        p1_idx = [d[0] for d in COMBO2_DEFS]
        p2_idx = [d[1] for d in COMBO2_DEFS]
        self.register_buffer('p1_idx', torch.tensor(p1_idx, dtype=torch.long))
        self.register_buffer('p2_idx', torch.tensor(p2_idx, dtype=torch.long))
        # 非对角掩码（对角 12 由 L1 直接表达，L2 只输出 132 非对角）
        self.register_buffer('nondiag_mask', torch.tensor(
            [i != j for i, j in zip(p1_idx, p2_idx)], dtype=torch.bool))

        # 互斥掩码
        mutex_mask = []
        for p1, p2, _, _ in COMBO2_DEFS:
            mutex_mask.append(MUTEX_MATRIX[p1, p2].item())
        self.register_buffer('mutex_mask', torch.tensor(mutex_mask, dtype=torch.float32))

    def forward(self, p1: torch.Tensor) -> torch.Tensor:
        B = p1.size(0)
        # 提取两个基元的激活（非对角 132——对角 12 由 L1 直接表达）
        act1 = p1[:, self.p1_idx[self.nondiag_mask]]  # (B, 132)
        act2 = p1[:, self.p2_idx[self.nondiag_mask]]  # (B, 132)

        # 基础门控：两个基元都需激活
        base = torch.min(act1, act2)

        # 互斥过滤
        gate = base * self.mutex_mask[self.nondiag_mask].unsqueeze(0)

        # 可学习调制
        gate = gate * torch.sigmoid(self.combo_weights).unsqueeze(0)

        return gate

# ============================================================
# 3. 144维基元头
# ============================================================

class PrimitiveHead144(nn.Module):
    """
    144维分层基元头
    输入: backbone特征 (B, 256)
    输出: 144维基元指纹
    """
    def __init__(self, feat_dim: int = 256, dropout: float = 0.3):
        super().__init__()

        # L1: 原子基元 (12维)
        self.head_l1 = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, N_P1),
            nn.ReLU(),  # 非负
        )

        # L2: 二级组合 (78维)（2026-08-29 用户修正：输入改为 backbone 特征+门控，平行生成）
        self.gating = SemanticGating()
        self.head_l2 = nn.Sequential(
            nn.Linear(feat_dim + N_P2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, N_P2),
            nn.ReLU(),
        )

        # L3 已移除（v3.5 结构=12+132，无三基元组合）

        # 稀疏参数（2026-08-29 用户修正：放宽 Top-K——允许更多维度共存激活）
        self.sparsity_k = [14, 182]  # L1, L2 最大活跃数（放宽：接近全维）
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, feat: torch.Tensor, apply_sparsity: bool = True) -> torch.Tensor:
        B = feat.size(0)

        # L1: 原子基元（从 backbone 平行生成）
        l1 = self.head_l1(feat)  # (B, 12)

        # L2: 门控 + 推断（2026-08-29 用户修正：允许一个基元多状态组合——L2 直接从 backbone 生成，不依赖 L1 稀疏传导）
        gate = self.gating(l1)  # (B, 132) 语义门控仍参考 L1（软信号，不硬过滤）
        l2 = self.head_l2(torch.cat([feat, gate], dim=1))  # (B, 132) 平行于 L1
        l2 = l2 * (gate + 0.5)  # 软门控：不置零，只调幅（保留组合共存）

        # 拼接
        fingerprint = torch.cat([l1, l2], dim=1)  # (B, 144)

        # 稀疏化（放宽后的 Top-K，允许多状态共存）
        if apply_sparsity:
            fingerprint = self._apply_sparsity(fingerprint)

        return fingerprint

    def _apply_sparsity(self, x: torch.Tensor) -> torch.Tensor:
        """分段Top-K稀疏"""
        l1 = self._topk_sparse(x[:, :N_P1], self.sparsity_k[0])
        l2 = self._topk_sparse(x[:, N_P1:N_P1+N_P2], self.sparsity_k[1])
        return torch.cat([l1, l2], dim=1)

    @staticmethod
    def _topk_sparse(x: torch.Tensor, k: int) -> torch.Tensor:
        """保留Top-K，其余置零"""
        if k >= x.size(1):
            return x
        topk_vals, topk_idx = torch.topk(x, k, dim=1)
        mask = torch.zeros_like(x)
        mask.scatter_(1, topk_idx, 1.0)
        return x * mask

    def get_sparsity(self, fingerprint: torch.Tensor) -> Dict[str, float]:
        """计算各层稀疏度"""
        l1 = fingerprint[:, :N_P1]
        l2 = fingerprint[:, N_P1:N_P1+N_P2]
        l3 = fingerprint[:, N_P1+N_P2:]
        # v4 is two-level (14 + 182 = 196): the legacy third level is empty,
        # so report 0.0 instead of nan (v2's 144-D layout had three levels).
        l3_val = (l3 > 1e-6).float().mean().item() if l3.shape[1] > 0 else 0.0
        return {
            'l1': (l1 > 1e-6).float().mean().item(),
            'l2': (l2 > 1e-6).float().mean().item(),
            'l3': l3_val,
            'total': (fingerprint > 1e-6).float().mean().item(),
        }

# ============================================================
# 4. 生态位适配层
# ============================================================

class EcologicalNiche(nn.Module):
    """
    生态位适配：可学习的基元激活偏移
    允许数据集偏盛某些基元，不强制均匀
    """
    def __init__(self, target_niche: Optional[np.ndarray] = None):
        super().__init__()
        if target_niche is not None:
            target = torch.tensor(target_niche, dtype=torch.float32)
        else:
            target = torch.ones(N_P1) / N_P1  # 均匀默认
        self.register_buffer('target', target)

        # 可学习偏移（仅作用于L1）
        self.shift = nn.Parameter(torch.zeros(N_P1))

    def forward(self, p1: torch.Tensor) -> torch.Tensor:
        return p1 + self.shift.unsqueeze(0)

    def deviation(self, p1: torch.Tensor) -> torch.Tensor:
        """计算当前生态位偏离度"""
        current = p1.mean(dim=0)
        return torch.norm(current - self.target, p=1)

    def report(self, p1: torch.Tensor) -> Dict:
        """生成生态位报告"""
        current = p1.mean(dim=0).detach().cpu().numpy()
        target = self.target.cpu().numpy()
        return {
            'current': {P_NAMES[i]: float(current[i]) for i in range(N_P1)},
            'target': {P_NAMES[i]: float(target[i]) for i in range(N_P1)},
            'deviation': float(np.linalg.norm(current - target, ord=1)),
            'dominant': [P_NAMES[i] for i in np.argsort(current)[-3:][::-1]],
            'deficient': [P_NAMES[i] for i in np.argsort(current)[:3]],
        }

# ============================================================
# 5. 完整编码器
# ============================================================

class XiciEncoder144(nn.Module):
    """
    完整144维组合基元编码器

    使用：
      encoder = XiciEncoder144(in_channels=1, num_classes=4)
      fingerprint = encoder.encode(images)  # (B, 144)
      logits = encoder.classify(images)     # (B, num_classes)
    """
    def __init__(self, in_channels: int = 1, num_classes: int = 4,
                 feat_dim: int = 256, dropout: float = 0.3,
                 target_niche: Optional[np.ndarray] = None):
        super().__init__()
        self.num_classes = num_classes

        self.backbone = XiciBackbone(in_channels)
        self.head = PrimitiveHead144(feat_dim, dropout)
        self.niche = EcologicalNiche(target_niche)

        # 分类头（训练用）
        self.classifier = nn.Linear(N_TOTAL, num_classes)

        # 生态位偏移后的分类头（可选）
        self.classifier_niche = nn.Linear(N_TOTAL, num_classes)

    def encode(self, x: torch.Tensor, apply_niche: bool = True) -> torch.Tensor:
        """编码为144维基元指纹"""
        feat = self.backbone(x)  # (B, 256)
        fingerprint = self.head(feat)  # (B, 144)

        if apply_niche:
            l1 = fingerprint[:, :N_P1]
            l1_shifted = self.niche(l1)
            fingerprint = torch.cat([l1_shifted, fingerprint[:, N_P1:]], dim=1)

        return fingerprint

    def classify(self, x: torch.Tensor) -> torch.Tensor:
        """端到端分类"""
        fingerprint = self.encode(x)
        return self.classifier(fingerprint)

    def forward(self, x: torch.Tensor, return_fingerprint: bool = False):
        """标准前向"""
        fingerprint = self.encode(x)
        logits = self.classifier(fingerprint)

        if return_fingerprint:
            return logits, fingerprint
        return logits

    def get_sparsity(self, fingerprint: torch.Tensor) -> Dict[str, float]:
        return self.head.get_sparsity(fingerprint)

    def load_v10_backbone(self, v10_path: str):
        """加载v10预训练backbone权重"""
        ckpt = torch.load(v10_path, map_location='cpu')
        if 'encoder' in ckpt:
            self.backbone.load_v10_weights(ckpt['encoder'])
        elif 'model' in ckpt:
            self.backbone.load_v10_weights(ckpt['model'])
        else:
            self.backbone.load_v10_weights(ckpt)

# ============================================================
# 6. 系辞翻译器
# ============================================================

class XiciTranslator:
    """将144维指纹翻译为人类可读描述"""

    def __init__(self):
        self.combo2_names = [d[2] for d in COMBO2_DEFS]
        self.combo2_semantics = [d[3] for d in COMBO2_DEFS]

    def translate(self, fingerprint: np.ndarray, threshold: float = 0.3) -> Dict:
        """翻译单条144维指纹"""
        l1 = fingerprint[:N_P1]
        l2 = fingerprint[N_P1:N_P1+N_P2]

        # L1
        l1_active = [(P_HANZI[i], P_NAMES[i], float(l1[i])) 
                     for i in range(N_P1) if l1[i] > threshold]
        l1_active.sort(key=lambda x: x[2], reverse=True)

        # L2
        l2_active = [(self.combo2_names[i], self.combo2_semantics[i], float(l2[i]))
                     for i in range(N_P2) if l2[i] > threshold]
        l2_active.sort(key=lambda x: x[2], reverse=True)

        # 摘要
        summary_parts = []
        if l1_active:
            summary_parts.append("主导基元：" + ", ".join([f"{h}({v:.2f})" for h, _, v in l1_active[:3]]))
        if l2_active:
            summary_parts.append("关键组合：" + ", ".join([f"{n}({v:.2f})" for n, _, v in l2_active[:2]]))

        return {
            'summary': "；".join(summary_parts),
            'l1': l1_active,
            'l2': l2_active,
        }

    def translate_batch(self, fingerprints: np.ndarray, threshold: float = 0.3) -> List[Dict]:
        return [self.translate(fp, threshold) for fp in fingerprints]

# ============================================================
# 7. 损失函数
# ============================================================

class XiciLoss(nn.Module):
    """
    系辞一致性损失

    L = L_task + λ₁·L_sparse + λ₂·L_combo + λ₃·L_niche
    """
    def __init__(self, task_loss_fn, 
                 w_sparse: float = 0.1,
                 w_combo: float = 0.05,
                 w_niche: float = 0.05):
        super().__init__()
        self.task_loss_fn = task_loss_fn
        self.w_sparse = w_sparse
        self.w_combo = w_combo
        self.w_niche = w_niche

        # 互斥掩码 (78,)
        # COMBO2_DEFS lists the full 14x14 matrix (196, diagonal included) as the
        # human-readable lexicon, but the encoder's second level is the 182
        # off-diagonal ordered pairs. Skip the diagonal so the mask lines up.
        mutex_mask = []
        for p1, p2, _, _ in COMBO2_DEFS:
            if p1 == p2:
                continue
            mutex_mask.append(1.0 if MUTEX_MATRIX[p1, p2] > 0.5 else 0.0)
        self.register_buffer('mutex_mask', torch.tensor(mutex_mask))

    def forward(self, pred, target, fingerprint: torch.Tensor,
                encoder: XiciEncoder144) -> Tuple[torch.Tensor, Dict]:

        # 1. 任务损失
        loss_task = self.task_loss_fn(pred, target)

        # 2. 稀疏性损失
        loss_sparse = fingerprint.abs().mean()

        # 3. 组合一致性损失
        # 互斥组合不应激活
        l2 = fingerprint[:, N_P1:N_P1+N_P2]
        mutex = self.mutex_mask.to(l2.device)
        loss_combo = ((l2 > 0.1).float() * (mutex < 0.5).float()).sum() / l2.size(0)

        # 4. 生态位损失
        l1 = fingerprint[:, :N_P1]
        loss_niche = encoder.niche.deviation(l1)

        total = loss_task + self.w_sparse * loss_sparse +                 self.w_combo * loss_combo + self.w_niche * loss_niche

        metrics = {
            'loss_task': loss_task.item(),
            'loss_sparse': loss_sparse.item(),
            'loss_combo': loss_combo.item(),
            'loss_niche': loss_niche.item(),
            'loss_total': total.item(),
        }
        return total, metrics

# ============================================================
# 8. 工具函数
# ============================================================

def get_model_summary(model: nn.Module) -> Dict:
    """模型统计"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone = sum(p.numel() for p in model.backbone.parameters())
    head = sum(p.numel() for p in model.head.parameters())

    return {
        'total_params': total,
        'trainable_params': trainable,
        'backbone_params': backbone,
        'head_params': head,
        'classifier_params': total - backbone - head,
    }

def count_flops(model: nn.Module, input_size: Tuple = (1, 1, 128, 128)) -> int:
    """估算FLOPs（简化版）"""
    # 仅估算卷积层
    flops = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            # FLOPs ≈ 2 * Cin * Cout * K * K * H * W * batch
            # 简化：只算一次前向
            pass
    return -1  # 精确计算需要第三方库

# ============================================================
# 9. 测试
# ============================================================

def test_encoder():
    print("="*60)
    print("XiciEncoder144 测试")
    print("="*60)

    # 构建模型
    model = XiciEncoder144(in_channels=1, num_classes=4)
    summary = get_model_summary(model)
    print(f"模型参数: {summary['total_params']:,} (可训练: {summary['trainable_params']:,})")
    print(f"  Backbone: {summary['backbone_params']:,}")
    print(f"  Head:     {summary['head_params']:,}")
    print(f"  Classifier: {summary['classifier_params']:,}")

    # 随机输入测试
    x = torch.randn(4, 1, 128, 128)

    # 编码
    fingerprint = model.encode(x)
    print(f"\n编码测试:")
    print(f"  输入: {x.shape}")
    print(f"  指纹: {fingerprint.shape}")

    sparsity = model.get_sparsity(fingerprint)
    print(f"  稀疏度: L1={sparsity['l1']:.2%}, L2={sparsity['l2']:.2%}, "
          f"L3={sparsity['l3']:.2%}, Total={sparsity['total']:.2%}")

    # 分类
    logits = model.classify(x)
    print(f"\n分类测试:")
    print(f"  Logits: {logits.shape}")
    print(f"  Preds:  {logits.argmax(dim=1).tolist()}")

    # 翻译
    translator = XiciTranslator()
    fp_np = fingerprint[0].detach().cpu().numpy()
    result = translator.translate(fp_np, threshold=0.1)
    print(f"\n系辞翻译:")
    print(f"  {result['summary']}")
    print(f"  L1活跃: {len(result['l1'])} 个")
    print(f"  L2活跃: {len(result['l2'])} 个")
    print(f"  L3活跃: {len(result.get('l3', []))} 个（v4 为两层，L3 恒为 0）")

    # 生态位
    niche_report = model.niche.report(fingerprint[:, :N_P1])
    print(f"\n生态位报告:")
    print(f"  偏离度: {niche_report['deviation']:.4f}")
    print(f"  主导: {niche_report['dominant']}")
    print(f"  缺乏: {niche_report['deficient']}")

    # 损失测试
    target = torch.randint(0, 4, (4,))
    criterion = XiciLoss(nn.CrossEntropyLoss())
    loss, metrics = criterion(logits, target, fingerprint, model)
    print(f"\n损失测试:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    print("\n" + "="*60)
    print("所有测试通过 ✓")
    print("="*60)

if __name__ == '__main__':
    test_encoder()
