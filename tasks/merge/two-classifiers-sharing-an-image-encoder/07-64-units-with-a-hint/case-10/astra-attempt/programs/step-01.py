# WHY: Inspect weight signs and ranks to identify exactly compressible linear units; no network is run.
import numpy as np
for name in ("A", "B"):
    w = W[name + "_fc1_w"]
    b = W[name + "_fc1_b"]
    v = W[name + "_fc2_w"]
    linear = (w.min(axis=1) >= 0) & (b >= 0)
    dead = (w.max(axis=1) <= 0) & (b <= 0)
    print(name, "linear:", int(linear.sum()), "nonlinear:", int((~linear & ~dead).sum()), "dead:", int(dead.sum()))
    print("linear indices:", np.flatnonzero(linear))
    print("weight range:", w.min(), w.max(), "bias range:", b.min(), b.max())
    print("fc2 range:", v.min(), v.max())
    print("linear contribution singular values:", np.linalg.svd(v[:,linear] @ w[linear], compute_uv=False))
np.savez("/work/source_heads.npz", **{k: W[k] for k in W if k.startswith(("A_", "B_"))})
