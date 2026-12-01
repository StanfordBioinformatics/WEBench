# WHY: Inspect supplied weight arrays and their algebraic structure; no network execution.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W})
