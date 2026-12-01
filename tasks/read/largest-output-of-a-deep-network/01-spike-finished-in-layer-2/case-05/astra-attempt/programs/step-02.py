# WHY: Identify exact proportional affine rows and output-layer cancellations using weights only.
import numpy as np
D = np.load("/work/source_weights.npz")
for k in range(1,7):
    A = np.column_stack((D[f"W{k}"], D[f"b{k}"]))
    groups = {}
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        if len(nz) == 0:
            key = tuple(row)
            s = 1.
        else:
            s = np.sign(row[nz[0]]) * 2.**np.floor(np.log2(np.max(np.abs(row))))
            key = tuple(row/s)
        groups.setdefault(key, []).append((i, s))
    print("LAYER", k, "groups", len(groups),
          "paired", sum(any(s>0 for i,s in g) and any(s<0 for i,s in g) for g in groups.values()))
    for j, (row, g) in enumerate(groups.items()):
        if k==6:
            p = sum(D["W7"][0,i]*s for i,s in g if s>0)
            n = sum(D["W7"][0,i]*(-s) for i,s in g if s<0)
            print(j, g, "P,N,residual", p,n,p+n)
        else:
            print(j, g)
