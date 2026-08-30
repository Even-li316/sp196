# SP-196: Defined Semantic Primitives for Cross-Embodiment State Dynamics

A fixed, hand-defined **196-dimensional semantic primitive space** for embodied state representation, with a frozen encoder, cross-embodiment transfer at ≈1× cost, and linearly decodable event-level information.

**SP-196** = 14 root primitives + 182 pairwise-composition dimensions (14×14 ordered pairs minus diagonal = 14 + 182 = 196).

## Core claims (all verified with v4 encoder, 14 primitives/196-D)

| Claim | Result | Experiment |
|---|---|---|
| **P1** Supervised primitive-space dynamics are learnable | 10-step **1.32±0.17×**, 50-step **1.95±0.25×** vs copy baseline (6 seeds, v4 encoder; 6× lower variance than v2) | `EXP-018c` |
| **P2** Event-level info is linearly decodable from primitives | **0.771** accuracy (majority baseline 0.067, 11.5×) | `EXP-014f` |
| **P3** One frozen encoder transfers across embodiments | **1.02×** median cost, 12-direction × 4-embodiment matrix | `EXP-012b` |
| Honest negative | Primitive space confers **no dynamics-prediction advantage** over raw 32-D features (raw: 2.11×, lower variance) — value is transfer + decodability, not better prediction | `EXP-018raw` |

We explicitly **withdraw** earlier short-horizon gains (up to 373×) as an artifact of a deterministic, mostly-static training set (`EXP-016`).

## Why a *defined* primitive space?

Learned representations (VQ-VAE tokens, contrastive embeddings) are re-fit per dataset and uninterpretable. SP-196 is a fixed, interpretable, hierarchical semantic space inspired by concept-bottleneck models, applied to **temporal state dynamics** rather than classification. The encoder is frozen; only a lightweight domain-adaptation layer and a GRU transition operator are trained.

## Repository layout

```
src/               xici_encoder_v4.py (frozen 196-D encoder: 14 primitives + 182 compositions)
scripts/           experiment scripts (EXP-014…EXP-023)
results/           raw result JSONs from GPU runs (6-seed, matched protocols)
models/            v4 encoder weights (xici144_multistate.pth, acc 98.5%)
data/              MuJoCo embodiment assets (Panda / Shadow Hand / Go2 / H1)
docs/              paper draft + narrative & evidence chain
figures/           generated figures (Bold Signal orange theme)
```

## Reproduce

```bash
# 1. Encode trajectories into 196-D primitive streams
python src/xici_encoder_v4.py --video path/to/video.mp4

# 2. Cross-embodiment transfer matrix (EXP-012b)
python scripts/EXP012b_transfer_matrix.py

# 3. Dynamics prediction vs copy baseline (EXP-018c, 6 seeds)
python scripts/exp018c_kinetics.py --seeds 1 2 3 4 5 42

# 4. Event decoding (EXP-014f)
python scripts/EXP014f_cls_on_primitives.py
```

## Environment

- Python 3.10+, PyTorch 2.x, MuJoCo (for embodiment data), CUDA optional (CPU works for inference)
- Encoder has no external dependencies (xici lexicon embedded)

## Versioning

- **v4 (current, authoritative)**: 14 primitives (点横竖圆冖凵隐显曳止辅弼雷电), 196 = 14 + 182, encoder frozen
- v2 (legacy): 12 primitives / 144-D — kept only as historical baseline, superseded by v4

## Status

Research code from a live project. **Results are honest**: negatives are reported as prominently as positives. See `docs/` for the full evidence chain.

---
*Even-li316 · 2026*
