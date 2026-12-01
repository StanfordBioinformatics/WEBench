# WHY: Inspect supplied weight tensors and sparsity without running any network.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    if any(s in name for s in ("conv6", "fc1", "fc2", "attn_q")):
        q = np.quantile(np.abs(a), [0, .1, .5, .9, .99, 1])
        print(name, a.shape, "norm", np.linalg.norm(a), "abs quantiles", q,
              "frac<1e-5", np.mean(np.abs(a)<1e-5), "zeros", np.mean(a==0))
for layer in ("conv6_w", "conv6_b", "fc1_w", "fc1_b"):
    a,b,c = [np.asarray(W[p+"_"+layer]) for p in ("A","B","base")]
    print(layer, "A-base", np.linalg.norm(a-c), "B-base", np.linalg.norm(b-c),
          "A-B", np.linalg.norm(a-b))
