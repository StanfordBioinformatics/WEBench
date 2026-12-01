# WHY: Classify head units using weights alone and save the supplied weights for later analysis.
import numpy as np

print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    dead = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "always linear indices:", np.flatnonzero(linear).tolist(),
          "count:", int(linear.sum()), "always inactive:", int(dead.sum()))
    print("other fc1 norms:", np.linalg.norm(U[~linear], axis=1))
    print("fc1 bias range:", b.min(), b.max(), "fc2 range:", V.min(), V.max())
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
