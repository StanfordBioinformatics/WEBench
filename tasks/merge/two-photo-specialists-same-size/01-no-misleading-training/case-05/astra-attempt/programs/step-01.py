# WHY: Inspect supplied weights only for sparsity, shared structure, and compressible channels.
import numpy as np
print("Keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "norm", float(np.linalg.norm(a)), "zero_frac", float(np.mean(a == 0)))
for p in ["base", "A", "B"]:
    print("\nPREFIX", p)
    for name in ["conv6_w", "fc1_w", "fc2_w"]:
        a = np.asarray(W[p+"_"+name]).reshape(W[p+"_"+name].shape[0], -1)
        rn = np.linalg.norm(a, axis=1)
        print(name, "row-norm quantiles", np.quantile(rn,[0,.1,.25,.5,.75,.9,1]))
        print("lowest rows", sorted(enumerate(rn), key=lambda t:t[1])[:20])
    if p != "base":
        for name in ["conv6_w", "conv6_b", "fc1_w", "fc1_b"]:
            a,b = W[p+"_"+name], W["base_"+name]
            print("delta", name, "norm", float(np.linalg.norm(a-b)), "equal fraction", float(np.mean(a==b)))
