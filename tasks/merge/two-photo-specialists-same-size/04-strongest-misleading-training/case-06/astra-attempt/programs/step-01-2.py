# WHY: Inspect only supplied weights for scale, sparsity, and changes from BASE.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    if k.startswith(("A_", "B_")) or k in ("base_attn_q", "base_conv6_w", "base_fc1_w"):
        print(k, a.shape, "norm", np.linalg.norm(a), "range", (a.min(), a.max()),
              "zero_frac", np.mean(a == 0))
for layer in ("conv6_w", "conv6_b", "fc1_w", "fc1_b"):
    base = W["base_"+layer]
    for s in ("A","B"):
        d = W[s+"_"+layer]-base
        print(s,layer,"delta_norm",np.linalg.norm(d),"relative",np.linalg.norm(d)/(np.linalg.norm(base)+1e-30))
