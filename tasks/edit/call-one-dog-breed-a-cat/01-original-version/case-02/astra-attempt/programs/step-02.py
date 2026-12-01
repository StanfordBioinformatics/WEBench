# WHY: Inspect the supplied edit metadata and weight statistics using weights only.
import numpy as np
print("Available arrays:", list(W.keys()))
for k in W.keys():
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype,
          "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
for k in ("edit_spec", "cand_onehot", "fc1_b", "fc2_b", "attn_q"):
    print(k, np.asarray(W[k]))
