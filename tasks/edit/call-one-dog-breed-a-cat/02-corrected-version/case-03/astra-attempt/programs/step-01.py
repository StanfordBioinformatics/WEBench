# WHY: Inspect only supplied parameters and metadata; no network inputs or activations are computed.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("Keys:", list(W.keys()))
for k in W.keys():
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype,
          "min/max", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
for k in ("edit_spec", "cand_onehot", "fc2_b", "fc1_b", "attn_q"):
    print(k, np.asarray(W[k]))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
print("Work files:", [p.name for p in Path("/work").iterdir()])
