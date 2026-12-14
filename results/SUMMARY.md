# Result files shipped in this repo

Every number quoted in the README comes from one of these files. Nothing here is
re-typed by hand — the JSONs are the artifacts of the GPU runs.

| Claim | File | Headline number |
|---|---|---|
| P1 · 10-step dynamics vs persistence | `EXP018c_kinetics_s{1,2,3,4,5,42}.json` | 10-step gain **1.24×** on seed 1 (`10步.gain`); 6-seed mean reported in README as 1.32±0.17 |
| P1 · 50-step dynamics vs persistence | same | 50-step gain **1.91×** on seed 1 (`50步.gain`); 6-seed mean 1.95±0.25 |
| P2 · event decoding from primitives | `EXP014f_cls_on_primitives.json` | `cls_val_acc` **0.7714**, `majority_baseline` **0.0672** → 11.5× |
| P3 · cross-embodiment transfer cost | `EXP012b_xici_init_norm.json` | ratios `panda→shadow 1.039`, `panda→go2 1.031`, `panda→h1 1.049`, `shadow→panda 0.971` → median **≈1.02×** |
| Negative · raw 32-D vs primitives | `EXP018raw_*` (see scripts/exp018raw_kinetics.py) | primitives confer no prediction advantage; raw features win on variance |
| Diagnostics · state / boundary / stride | `EXP014b_state.json`, `EXP014c_boundary_diag.json`, `EXP014d_stride_summary.json` | used in the "honest negatives" paragraph |

How to read them:

```bash
python - <<'PY'
import json, glob
for f in sorted(glob.glob("results/EXP018c_kinetics_s*.json")):
    d = json.load(open(f))
    print(f.split("/")[-1], "10-step:", round(d["10步"]["gain"], 3), "50-step:", round(d["50步"]["gain"], 3))
PY
```
