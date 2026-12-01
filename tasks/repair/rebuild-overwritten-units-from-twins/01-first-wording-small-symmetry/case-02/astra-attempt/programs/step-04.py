# WHY: Construct the certified orbit-completion repair and verify exact symmetry and preservation of every intact unit.
import numpy as np
from collections import Counter

P = np.load("/work/repair_plan.npz")
S = np.load("/work/structure.npz")
damaged = P["damaged"].tolist()
missing = P["missing"]
missing_signs = P["missing_signs"]
group = S["group"]

W1 = np.array(W["W1"], dtype=np.float64, copy=True)
b1 = np.array(W["b1"], dtype=np.float64, copy=True)
out = np.asarray(W["W2"]).ravel()

assignments = []
for s in (-1, 1):
    slots = [u for u in damaged if np.sign(out[u]) == s]
    targets = np.flatnonzero(missing_signs == s)
    assert len(slots) == len(targets)
    for u, j in zip(slots, targets):
        restored = missing[j] / abs(out[u])
        W1[u] = restored[:14]
        b1[u] = restored[14]
        assignments.append((u, int(j)))

intact = [u for u in range(40) if u not in damaged]
assert np.array_equal(W1[intact].view(np.uint64),
                      np.asarray(W["W1"])[intact].view(np.uint64))
assert np.array_equal(b1[intact].view(np.uint64),
                      np.asarray(W["b1"])[intact].view(np.uint64))
changed = np.flatnonzero(np.any(W1 != W["W1"], axis=1) | (b1 != W["b1"])).tolist()
assert changed == damaged
assert np.all(np.isfinite(W1)) and np.all(np.isfinite(b1))
assert max(np.max(np.abs(W1)), np.max(np.abs(b1))) <= 1e6

A = np.column_stack([W1, b1]) * np.abs(out)[:, None]
Q = np.rint(16*A).astype(np.int64)
assert np.array_equal(Q/16.0, A)
def signature(p):
    return Counter((int(np.sign(out[u])),
                    tuple(int(v) for v in Q[u, np.r_[p, 14]]))
                   for u in range(40))
base = signature(np.arange(14))
assert all(signature(p) == base for p in group)

np.savez("/work/answer.npz", W1=W1, b1=b1)
print("Saved /work/answer.npz")
print("Changed units:", changed)
print("Assignments (unit, missing-row index):", sorted(assignments))
print("Every intact weight preserved bit-for-bit.")
print("Signed rescaled weight multiset is exactly closed under all four group elements.")
print("Maximum submitted magnitude:", max(np.max(np.abs(W1)), np.max(np.abs(b1))))
