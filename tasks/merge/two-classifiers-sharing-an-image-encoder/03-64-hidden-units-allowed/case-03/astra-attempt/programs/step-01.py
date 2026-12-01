# WHY: Inspect supplied weights for globally active/inactive ReLU units and weight ranks; no network inputs or activations are computed.
import numpy as np
print("Weight keys:", list(W.keys()))
for name in ("A", "B"):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    active = np.all(U >= 0, axis=1) & (b >= 0)
    inactive = np.all(U <= 0, axis=1) & (b <= 0)
    other = ~(active | inactive)
    print(name, "always active:", int(active.sum()), "always inactive:", int(inactive.sum()), "other:", int(other.sum()))
    print("other indices:", np.flatnonzero(other))
    print("fc1 bias range:", b.min(), b.max())
    print("number of negative incoming coefficients per unit:", np.sum(U < 0, axis=1))
    L = V[:, active] @ U[active]
    print("linear contribution singular values:", np.linalg.svd(L, compute_uv=False))
