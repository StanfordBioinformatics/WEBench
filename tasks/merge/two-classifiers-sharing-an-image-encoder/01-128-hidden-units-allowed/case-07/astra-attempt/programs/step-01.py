# WHY: Inspect weight signs and affine ranks to find an exact, weight-only merge.
import numpy as np
print("Arrays:", sorted(W.keys()))
for name in ("A", "B"):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    positive = (U.min(axis=1) >= 0) & (b >= 0)
    negative = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "always-active", int(positive.sum()), "always-zero", int(negative.sum()),
          "other", int((~positive & ~negative).sum()))
    print("Weight ranges:", U.min(), U.max(), b.min(), b.max())
    print("Affine contribution singular values:", np.linalg.svd(V[:,positive] @ U[positive], compute_uv=False))
print("Final trunk bias range:", W["trunk_conv6_b"].min(), W["trunk_conv6_b"].max())
