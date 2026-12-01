# WHY: Identify proportional affine rows and their output coefficients using weights only.
import numpy as np
D = np.load("/work/source_weights.npz")
for k in range(1,7):
    A = np.column_stack((D[f"W{k}"], D[f"b{k}"]))
    groups = {}
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        if not len(nz):
            key = tuple(row); scale = 0.
        else:
            scale = row[nz[0]]
            key = tuple(row / scale)
        groups.setdefault(key, []).append((i, scale))
    print("Layer", k, "proportional groups:", len(groups),
          "sizes:", sorted([len(v) for v in groups.values()]))
    if k in (1, 6):
        for v in groups.values():
            print(v, ("output coefficients: " + str(D["W7"][0, [i for i,s in v]])) if k==6 else "")
