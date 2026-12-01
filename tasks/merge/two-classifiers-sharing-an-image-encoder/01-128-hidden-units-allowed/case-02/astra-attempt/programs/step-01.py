# WHY: Inspect weights only to identify globally linear ReLU units and count the remaining nonlinear units.
import numpy as np
print(type(W))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    neg = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "nonnegative units:", int(pos.sum()), "zero-on-domain units:", int(neg.sum()),
          "remaining:", int((~(pos|neg)).sum()))
    print("fc1 range", U.min(), U.max(), "bias range", b.min(), b.max())
    print("linear contribution singular values:", np.linalg.svd(V[:,pos] @ U[pos], compute_uv=False))
print("keys:", list(W.keys()))
