# WHY: Inspect weight signs and ranks to find exact, weight-only compression opportunities.
import numpy as np
print("Weight keys:", list(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    positive = np.all(U >= 0, axis=1) & (b >= 0)
    negative = np.all(U <= 0, axis=1) & (b <= 0)
    print(name, "always-active:", int(positive.sum()), "always-zero:", int(negative.sum()),
          "other:", int((~(positive|negative)).sum()))
    print("positive indices:", np.flatnonzero(positive))
    print("fc1 row norm percentiles:", np.percentile(np.linalg.norm(U,axis=1), [0,10,25,50,75,90,100]))
    print("fc2 column norm percentiles:", np.percentile(np.linalg.norm(V,axis=0), [0,10,25,50,75,90,100]))
    print("fc1 bias range:", b.min(), b.max())
    print("linear map singular values:", np.linalg.svd(V[:,positive] @ U[positive],compute_uv=False))
