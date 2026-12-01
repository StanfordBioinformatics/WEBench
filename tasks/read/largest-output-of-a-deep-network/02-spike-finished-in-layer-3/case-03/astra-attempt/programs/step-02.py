# WHY: Identify exact proportional affine rows and matrix ranks from weights alone.
import numpy as np
from collections import defaultdict
for k in range(1,7):
    A = np.column_stack((W[f"W{k}"], W[f"b{k}"]))
    groups = defaultdict(list)
    for i,r in enumerate(A):
        nz = np.flatnonzero(r)
        if not len(nz):
            groups[("zero",)].append((i,0.))
        else:
            p = r[nz[0]]
            groups[tuple(r/p)].append((i,float(p)))
    print("\nLAYER",k, "rank W",np.linalg.matrix_rank(A[:,:-1]),
          "rank augmented",np.linalg.matrix_rank(A), "groups",len(groups))
    print("groups:",list(groups.values()))
    print("singular values:",np.round(np.linalg.svd(A,compute_uv=False),7))
