# WHY: Inspect weight signs and ranks only; nonnegative fc1 rows are linear on g >= 0.
import numpy as np
print("Arrays:", sorted(W.keys()))
for name in ["A", "B"]:
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    nonneg = (U.min(axis=1) >= 0) & (b >= 0)
    nonpos = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "nonnegative units", np.flatnonzero(nonneg).tolist())
    print(name, "counts linear/dead/other", nonneg.sum(), nonpos.sum(), (~(nonneg|nonpos)).sum())
    print("fc1 weight range", U.min(), U.max(), "bias range", b.min(), b.max())
    print("number negative weights per row:", (U < 0).sum(axis=1).tolist())
    print("fc2 rank", np.linalg.matrix_rank(V))
    print("fc1 norm quantiles", np.quantile(np.linalg.norm(U, axis=1), [0,.1,.5,.9,1]))
