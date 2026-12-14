# SP-196: Defined Semantic Primitives for Cross-Embodiment State Dynamics

A fixed, hand-defined **196-dimensional semantic primitive space** for embodied state
representation, with a frozen encoder, cross-embodiment transfer at ≈1× cost, and
linearly decodable event-level information.

**SP-196** = 14 root primitives + 182 pairwise-composition dimensions (14×14 ordered
pairs minus the diagonal): 14 + 182 = 196.

## Quickstart — ~30 s on CPU, no data download

```bash
git clone https://github.com/Even-li316/sp196 && cd sp196
pip install -r requirements.txt
python src/xici_encoder_v4.py
```

It builds the encoder, encodes a random batch into 196-D fingerprints, translates one
fingerprint back into primitives, and prints the loss breakdown. Success looks like:

```
模型参数: ...  (可训练: ...)
编码测试:
  输入: torch.Size([4, 1, 128, 128])
  指纹: torch.Size([4, 196])
系辞翻译:
  主导基元：...；关键组合：...
生态位报告:
  偏离度: ...
所有测试通过 ✓
```

One file, no pretrained weights, no GPU. If it does not print `所有测试通过 ✓`, the
install is broken — open an issue with the traceback.

## What this is

Learned representations (VQ-VAE tokens, contrastive embeddings) are re-fit per dataset
and are not readable. SP-196 is a **fixed, interpretable, hierarchical semantic space**
— in the spirit of concept-bottleneck models, but applied to *temporal state dynamics*
rather than classification. The encoder is frozen; only a lightweight domain-adaptation
layer and a GRU transition operator are trained.

## Core claims (v4 encoder, 14 primitives / 196-D)

| Claim | Result | Evidence |
|---|---|---|
| **P1** Primitive-space dynamics are learnable | 10-step **1.32±0.17×**, 50-step **1.95±0.25×** vs copy-persistence baseline (6 seeds) | `results/EXP018c_kinetics_s*.json` |
| **P2** Event-level info is linearly decodable | **0.771** accuracy vs **0.067** majority baseline (11.5×) | `results/EXP014f_cls_on_primitives.json` |
| **P3** One frozen encoder transfers across embodiments | **1.02×** median cost, 12-direction × 4-embodiment matrix | `results/EXP012b_xici_init_norm.json` |
| **Honest negative** | Primitive space confers **no dynamics-prediction advantage** over raw 32-D features (raw: 2.11×, lower variance). The value is transfer + decodability, not better prediction | `scripts/exp018raw_kinetics.py` |

We explicitly **withdraw** earlier short-horizon gains (up to 373×) as an artifact of a
deterministic, mostly-static training set (`EXP-016`).

Per-claim provenance — which JSON holds which number, and how to re-read it — is in
[`results/SUMMARY.md`](results/SUMMARY.md).

## Repository layout

```
src/xici_encoder_v4.py   frozen 196-D encoder (14 primitives + 182 compositions)
scripts/                 experiment scripts that produced results/
results/                 raw result JSONs + SUMMARY.md (provenance per claim)
```

## What is *not* in this repo (deliberately)

This repo ships the **encoder source and the raw results**, not the full training rig:

- trained weights (`xici144_multistate.pth`, 98.5% train acc) — available on request
- MuJoCo embodiment assets (Panda / Shadow Hand / Go2 / H1) — third-party licences
- paper draft and the long-form evidence chain

The scripts under `scripts/` assume those assets exist and will not run end-to-end from
a fresh clone. The quickstart above is the part that does run.

## Environment

- Python 3.10+, PyTorch 2.x; CUDA optional (the quickstart runs on CPU)
- Beyond torch/numpy there are no dependencies — the lexicon is embedded in the encoder

## Versioning

- **v4 (current, authoritative)**: 14 primitives (点横竖圆冖凵隐显曳止辅弼雷电), 196 = 14 + 182, encoder frozen
- **v2 (legacy)**: 12 primitives / 144-D — historical baseline only, superseded by v4

## Status

Research code from a live project. **Results are reported honestly**: the negative
result sits in the same table as the positive ones, and one earlier claim is withdrawn
in this README rather than quietly dropped.

Replication attempts are welcome — a reproduction that fails is more useful to us than
one that agrees.

---
*Even-li316 · 2026*
