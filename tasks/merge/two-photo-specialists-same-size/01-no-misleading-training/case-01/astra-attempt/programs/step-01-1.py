# WHY: Inspect weight magnitudes, sparsity, and changes from BASE to identify a weight-only merging mechanism.
import numpy as np
print("keys", sorted(W.keys()))
for k in sorted(W.keys()):
    a = np.asarray(W[k])
    if k.startswith(("A_", "B_")) or k.startswith(("base_conv6", "base_fc1", "base_attn")):
        print(k, a.shape, "min/max", float(a.min()), float(a.max()),
              "norm", float(np.linalg.norm(a)), "zero%", float(np.mean(a == 0)*100),
              "abs quantiles", np.quantile(np.abs(a), [0,.1,.25,.5,.75,.9,.99,1]))
for name in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
    b=np.asarray(W["base_"+name])
    a=np.asarray(W["A_"+name])
    c=np.asarray(W["B_"+name])
    print("change", name, "base norm", np.linalg.norm(b), "A-base", np.linalg.norm(a-b),
          "B-base", np.linalg.norm(c-b), "A-B",np.linalg.norm(a-c))
