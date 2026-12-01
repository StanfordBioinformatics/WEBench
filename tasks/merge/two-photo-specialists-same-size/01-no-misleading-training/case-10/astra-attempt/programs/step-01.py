# WHY: Inspect only supplied weights to identify sparsity, inactive units, and changes from BASE.
import numpy as np
print("Keys:", list(W.keys()))
for key in W:
    a = np.asarray(W[key])
    if key.startswith(("A_", "B_")) or key in ("base_conv6_w", "base_conv6_b", "base_fc1_w", "base_fc1_b", "base_attn_q"):
        ab = np.abs(a)
        print(key, a.shape, "norm", np.linalg.norm(a), "range", (a.min(),a.max()),
              "zeros", np.mean(a == 0), "abs quantiles", np.quantile(ab,[0,.1,.5,.9,.99,1]))
for s in ("A","B"):
    for k in ("conv6_w","conv6_b","fc1_w","fc1_b"):
        a,b = np.asarray(W[s+"_"+k]), np.asarray(W["base_"+k])
        print(s,k,"delta norm",np.linalg.norm(a-b),"relative",np.linalg.norm(a-b)/np.linalg.norm(b),
              "same fraction",np.mean(a==b))
