# WHY: Inspect weights and classify fc1 units by exact sign conditions; no network is run.
import numpy as np
print("Weight keys:", list(W.keys()))
for name in ("A", "B"):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    dead = (U.max(axis=1) <= 0) & (b <= 0)
    other = ~(linear | dead)
    print(name, "linear", int(linear.sum()), "dead", int(dead.sum()), "other", int(other.sum()))
    print("other indices:", np.flatnonzero(other))
    print("fc1 norms:", np.quantile(np.linalg.norm(U, axis=1), [0, .25, .5, .75, 1]))
    print("fc2 norms:", np.quantile(np.linalg.norm(V - V.mean(axis=0), axis=0), [0, .25, .5, .75, 1]))
    print("bias range:", b.min(), b.max())
