# WHY: Inspect weight shapes, magnitudes, and sparsity without running any network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    if k.startswith(("A_", "B_")) or k in ("base_conv6_w","base_fc1_w","base_attn_q"):
        print(k, a.shape, "norm", np.linalg.norm(a), "max", np.max(np.abs(a)),
              "zero%", 100*np.mean(a == 0),
              "small%", [(t, round(100*np.mean(np.abs(a)<t),2)) for t in (1e-6,1e-4,1e-3,1e-2)])
