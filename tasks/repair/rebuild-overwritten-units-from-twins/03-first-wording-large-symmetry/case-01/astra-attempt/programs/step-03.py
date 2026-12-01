# WHY: Find missing ridge-orbit members and solve the finite orientation constraints from invariance.
import numpy as np
from itertools import product
d = np.load("/work/source_weights.npz")
G = np.load("/work/group.npy")
A = np.column_stack([d["W1"], d["b1"]])
c = d["W2"].ravel()
T = A * np.abs(c[:, None])
specs = [
    ("main", 0, -1, [0,2,4,6,7,8,9,10,13,14,15,17,19,20,21,23,27,29,30,31,32,33]),
    ("four", 3, 1, [3,28]),
    ("six", 22, 1, [22,24,26,35])
]
miss, signs, labels = [], [], []
for name, base, sign, inds in specs:
    orb = sorted({tuple(np.r_[T[base, g], T[base, 12]]) for g in G})
    existing = [tuple(T[i]) for i in inds]
    print(name, "orbit size", len(orb), "intact", len(existing),
          "unique intact", len(set(existing)))
    assert len(set(existing)) == len(existing)
    missing = [np.array(t) for t in orb if t not in set(existing)]
    for j, t in enumerate(missing):
        label = name + str(j)
        print(label, t.tolist())
        miss.append(t)
        signs.append(sign)
        labels.append(label)
M = np.array(miss)
s = np.array(signs)
damage = np.array([1,5,12,16,25,34])
intact = np.setdiff1d(np.arange(36), damage)
L_intact = np.sum(c[intact, None] * A[intact], axis=0)
# The |affine form| terms are invariant after completion. Hence their remaining
# signed linear coefficient must be fixed by every input generator.
valid = []
for orient in product([1,-1], repeat=len(M)):
    L = L_intact + np.sum((s * orient)[:, None] * M, axis=0)
    if all(np.array_equal(L[:12], L[g]) for g in G):
        valid.append(orient)
        print("INVARIANT ORIENTATIONS", list(zip(labels, orient)), "affine sum", L)
print("Orientation solutions", len(valid))
np.savez("/work/orbit_completion.npz", M=M, signs=s, damaged=damage,
         intact=intact, labels=np.array(labels), orientations=np.array(valid))
