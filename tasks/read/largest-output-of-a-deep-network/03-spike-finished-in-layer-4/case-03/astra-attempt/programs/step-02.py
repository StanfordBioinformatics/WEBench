# WHY: Identify exact affine-row symmetries and inspect sparse rows using weights alone.
import numpy as np
D = np.load("/work/source_weights.npz")
for k in range(1, 7):
    A = np.column_stack((D[f"W{k}"], D[f"b{k}"]))
    groups = {}
    for i, r in enumerate(A):
        nz = np.flatnonzero(r)
        if not len(nz):
            key = ("zero",)
            scale = 0.0
        else:
            scale = r[nz[0]]
            key = tuple(r / scale)
        groups.setdefault(key, []).append((i, scale))
    print("\nLAYER", k, "affine rank", np.linalg.matrix_rank(A), "groups", len(groups))
    print("Repeated groups:", [g for g in groups.values() if len(g)>1])
    if k >= 2:
        for i, row in enumerate(D[f"W{k}"]):
            nz = np.flatnonzero(row)
            if len(nz) <= 17:
                print("sparse row", i, "bias", D[f"b{k}"][i], "terms", list(zip(nz.tolist(),row[nz].tolist())))
print("W7", D["W7"])
print("b7", D["b7"])
