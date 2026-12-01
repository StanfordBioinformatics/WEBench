# WHY: Complete the intact scale-free orbits, modifying only certified damaged units,
# and verify the structural guarantees without evaluating any network inputs.
import numpy as np
from collections import defaultdict
A = np.load("/work/source_weights.npz")
perms = np.load("/work/group_permutations.npy")
damaged = np.load("/work/forced_damaged.npy")
assert len(damaged) == int(A["num_damaged"][0]) == 6
healthy = np.array(sorted(set(range(37)) - set(damaged.tolist())))
a = np.abs(A["W2"][0])
s = np.sign(A["W2"][0]).astype(int)
assert np.all(a > 0)
r = a[:, None] * A["W1"]
c = a * A["b1"]

clusters = defaultdict(list)
orbits = {}
for u in healthy:
    orb = {tuple(r[u, p]) for p in perms}
    key = (int(s[u]), float(c[u]), min(orb))
    clusters[key].append(int(u))
    orbits[key] = orb

required = defaultdict(list)
for key, units in sorted(clusters.items()):
    missing = orbits[key] - {tuple(r[u]) for u in units}
    for row in sorted(missing):
        required[key[0]].append((row, key[1]))

W1 = A["W1"].copy()
b1 = A["b1"].copy()
for sign in (-1, 1):
    slots = [int(u) for u in damaged if s[u] == sign]
    assert len(slots) == len(required[sign])
    for u, (row, bias) in zip(slots, required[sign]):
        W1[u] = np.asarray(row, dtype=np.float64) / a[u]
        b1[u] = bias / a[u]
        assert np.array_equal(a[u] * W1[u], np.asarray(row))
        assert a[u] * b1[u] == bias
        print("Filled unit", u, "sign", sign, "scale-free bias", bias)

changed = np.flatnonzero(
    np.any(W1 != A["W1"], axis=1) | (b1 != A["b1"])
)
assert np.array_equal(changed, damaged)
assert np.array_equal(W1[healthy].view(np.uint64),
                      A["W1"][healthy].view(np.uint64))
assert np.array_equal(b1[healthy].view(np.uint64),
                      A["b1"][healthy].view(np.uint64))
assert np.all(np.any(W1 != 0, axis=1))  # Property (a)

rr = a[:, None] * W1
cc = a * b1
unsigned = {(tuple(rr[u]), float(cc[u])) for u in range(37)}
assert len(unsigned) == 37  # Property (b)
signed = {(int(s[u]), tuple(rr[u]), float(cc[u])) for u in range(37)}
for u in range(37):
    for p in perms:
        assert (int(s[u]), tuple(rr[u, p]), float(cc[u])) in signed  # Property (c)

assert W1.dtype == b1.dtype == np.dtype("float64")
assert W1.shape == (37, 14) and b1.shape == (37,)
assert np.all(np.isfinite(W1)) and np.all(np.isfinite(b1))
assert max(np.max(np.abs(W1)), np.max(np.abs(b1))) <= 1e6
np.savez("/work/answer.npz", W1=W1, b1=b1)
print("Changed units:", changed.tolist())
print("Healthy rows and biases: bitwise unchanged")
print("Nonzero rows, uniqueness, and all 12 group actions: exact checks passed")
print("Maximum magnitudes:", np.max(np.abs(W1)), np.max(np.abs(b1)))
print("Saved /work/answer.npz; no network evaluations performed")
