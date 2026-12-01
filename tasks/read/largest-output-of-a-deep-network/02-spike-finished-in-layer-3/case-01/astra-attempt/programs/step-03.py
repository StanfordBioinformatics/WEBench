# WHY: Detect exact proportional affine rows and paired ReLU representations from weights alone.
import numpy as np
from collections import defaultdict
for k in range(1,7):
    A = np.column_stack([W[f"W{k}"], W[f"b{k}"]])
    groups = defaultdict(list)
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        if len(nz):
            scale = row[nz[0]]
            key = tuple(row / scale)
        else:
            scale, key = 0., tuple(row)
        groups[key].append((i,float(scale)))
    print("\nLAYER", k, "rank", np.linalg.matrix_rank(A), "groups", len(groups))
    for j,(key,items) in enumerate(groups.items()):
        print(j, items, "bias canonical", key[-1])
print("\nOutput weights:", W["W7"])
print("Output bias:", W["b7"])
