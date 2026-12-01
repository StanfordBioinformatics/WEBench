# WHY: Identify proportional and opposite affine rows, which permit exact algebraic simplification.
import numpy as np
D = np.load("/work/source_weights.npz")
for k in range(1, 7):
    A = np.column_stack((D[f"W{k}"], D[f"b{k}"]))
    groups = {}
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        if len(nz):
            s = row[nz[0]]
            key = tuple(np.round(row / s, 12))
        else:
            s, key = 0., tuple(row)
        groups.setdefault(key, []).append((i, float(s)))
    print(f"\nLayer {k}: rank={np.linalg.matrix_rank(A)}, {len(groups)} affine directions")
    print("Proportional groups:", [g for g in groups.values() if len(g) > 1])
    print("Single rows:", [g[0][0] for g in groups.values() if len(g) == 1])
print("\nOutput weights:", D["W7"].tolist(), "bias:", D["b7"].tolist())
