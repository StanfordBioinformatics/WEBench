# WHY: Complete the four missing weight orbits using ReLU's positive homogeneity,
# then verify exact weight-space symmetry and preservation of all other units.
import numpy as np
from collections import Counter
d = np.load("/work/given.npz")
w = d["W1"].copy()
b = d["b1"].copy()
c = d["W2"][0]
P = d["gens"][0]
# destination: (intact reference unit, permutation exponent)
repairs = {7: (0, 1), 6: (3, 6), 23: (4, 3), 21: (11, 3)}
for u, (v, k) in repairs.items():
    scale = abs(c[v]) / abs(c[u])
    w[u] = scale * (d["W1"][v] @ np.linalg.matrix_power(P, k))
    b[u] = scale * d["b1"][v]

changed = np.flatnonzero(np.any(w != d["W1"], axis=1) | (b != d["b1"]))
assert set(changed) == set(repairs)
intact = [u for u in range(29) if u not in repairs]
assert np.array_equal(w[intact], d["W1"][intact])
assert np.array_equal(b[intact], d["b1"][intact])
assert np.all(np.isfinite(w)) and np.all(np.isfinite(b))
assert max(np.max(np.abs(w)), np.max(np.abs(b))) <= 1e6

E = np.abs(c)[:,None] * np.column_stack([w,b])
def signature(e):
    return Counter((int(np.sign(c[u])), tuple(e[u])) for u in range(29))
EP = np.column_stack([E[:,:16] @ P, E[:,16]])
assert signature(E) == signature(EP)

# Flipping an affine form preserves its absolute-value kink but changes
# the linear term. Test all orientation choices for the four restored forms.
us = sorted(repairs)
invariant_flip_sets = []
for mask in range(1 << len(us)):
    flipped = [us[j] for j in range(len(us)) if mask & (1 << j)]
    slope = np.zeros(16, dtype=np.float64)
    for u in flipped:
        slope += np.sign(c[u]) * E[u,:16]
    if np.array_equal(slope @ P, slope):
        invariant_flip_sets.append(flipped)
assert invariant_flip_sets == [[]]

np.savez("/work/answer.npz", W1=w, b1=b)
print("Changed units:", changed.tolist())
print("Exact signed weight-orbit symmetry: verified")
print("All remaining rows and biases: identical")
print("Invariant orientation-flip choices:", invariant_flip_sets)
print("Saved /work/answer.npz")
