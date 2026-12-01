# WHY: Inspect only supplied weights for sparsity and structural differences that may permit a fixed-width merge.
import numpy as np
print("Keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    if any(s in name for s in ("conv6", "fc1", "fc2", "attn")):
        av = np.abs(a)
        print(name, a.shape, "norm", float(np.linalg.norm(a)), "max", float(av.max()),
              "abs quantiles", np.quantile(av, [0,.1,.25,.5,.75,.9,.99]).round(7),
              "frac<1e-6", float(np.mean(av<1e-6)))
for p in ("A","B"):
    for k in ("conv6_w","conv6_b","fc1_w","fc1_b"):
        a,b = np.asarray(W[p+"_"+k]), np.asarray(W["base_"+k])
        print(p,k,"delta norm",float(np.linalg.norm(a-b)),"base norm",float(np.linalg.norm(b)))
