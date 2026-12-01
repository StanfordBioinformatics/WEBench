# WHY: Apply an exact diagonal/permutation coordinate transformation to the
# output-relevant weights. This is weight analysis, not network execution.
import numpy as np

A, b, V = W["W"], W["b"], W["V"]
relevant = set(np.flatnonzero(np.any(V != 0, axis=0)).tolist())
while True:
    expanded = relevant | set(np.flatnonzero(np.any(A[sorted(relevant)] != 0, axis=0)).tolist())
    if expanded == relevant:
        break
    relevant = expanded
print("Output-relevant source indices:", sorted(relevant))

names = ["q7", "e7", "q8", "e8", "d8", "f", "q5", "e5", "qC", "eC", "dC"]
idx = np.array([11, 2, 7, 13, 14, 18, 5, 1, 4, 17, 16])
scales = np.array([1, 8, 1/32, 1, 2, 1/2, 1/16, 16, 16, 2, 32], dtype=np.float64)
assert set(idx.tolist()) == relevant
An = scales[:, None] * A[np.ix_(idx, idx)] / scales[None, :]
bn = scales * b[idx]
Vn = V[:, idx] / scales[None, :]
hn = scales * W["h0"][idx]

for i, name in enumerate(names):
    terms = [f"{An[i,j]:g}*{names[j]}" for j in range(len(names)) if An[i,j] != 0]
    print(f"{name}' = relu({' + '.join(terms)} + ({bn[i]:g}))")
print("Transformed initial-state tensor:", dict(zip(names, hn.tolist())))
print("Transformed readout:\n", Vn)
print("Readout bias:", W["c"])
np.savez("/work/normalized_source_weights.npz", W=An, b=bn, V=Vn, c=W["c"], h0=hn)
