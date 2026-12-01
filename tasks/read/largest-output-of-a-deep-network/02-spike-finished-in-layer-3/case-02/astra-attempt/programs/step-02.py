# WHY: Detect algebraic row relationships that can simplify the network exactly, without evaluating inputs.
import numpy as np
D = np.load("/work/source_weights.npz")
for k in range(1,7):
    A = np.column_stack((D[f"W{k}"], D[f"b{k}"]))
    groups = {}
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        scale = row[nz[0]] if len(nz) else 1.
        key = tuple(row/scale)
        groups.setdefault(key, []).append((i, float(scale)))
    print("\nLAYER", k, "rank", np.linalg.matrix_rank(A), "proportional groups", len(groups))
    print(list(groups.values()))
    if k == 1:
        for members in groups.values():
            i = members[0][0]
            print(i, A[i].tolist())
print("OUTPUT", D["W7"].tolist(), D["b7"])
