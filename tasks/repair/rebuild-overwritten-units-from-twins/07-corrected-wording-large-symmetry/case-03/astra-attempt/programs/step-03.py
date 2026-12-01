# WHY: Restore the four missing scale-free orbit members in the proven damaged slots and verify the stated structural guarantees exactly.
import numpy as np

analysis = np.load("/work/orbit_analysis.npz")
group = analysis["group"]
damaged = analysis["damaged"].tolist()
assert damaged == [1, 8, 10, 32]
intact = [u for u in range(40) if u not in damaged]

a = np.abs(W["W2"][0])
s = np.sign(W["W2"][0]).astype(int)
r = a[:,None] * W["W1"]
c = a * W["b1"]

existing = {(int(s[u]), float(c[u]), tuple(r[u])) for u in intact}
required = set()
for u in intact:
    for p in group:
        required.add((int(s[u]), float(c[u]), tuple(r[u,p])))
missing = sorted(required - existing)
assert len(existing) == 36
assert len(required) == 40
assert len(missing) == len(damaged) == 4

W1_new = np.array(W["W1"], dtype=np.float64, copy=True)
b1_new = np.array(W["b1"], dtype=np.float64, copy=True)
remaining = list(missing)
for u in damaged:
    index = next(j for j, member in enumerate(remaining) if member[0] == s[u])
    sign, bias, row = remaining.pop(index)
    W1_new[u] = np.array(row, dtype=np.float64) / a[u]
    b1_new[u] = bias / a[u]
    print("Repaired unit", u, "scale-free row", row, "scale-free bias", bias)
assert not remaining

# Exact preservation of every intact unit, including bit patterns.
assert np.array_equal(W1_new[intact].view(np.uint64),
                      np.array(W["W1"][intact]).view(np.uint64))
assert np.array_equal(b1_new[intact].view(np.uint64),
                      np.array(W["b1"][intact]).view(np.uint64))
changed = np.flatnonzero(np.any(W1_new != W["W1"], axis=1) | (b1_new != W["b1"])).tolist()
assert changed == damaged

r_new = a[:,None] * W1_new
c_new = a * b1_new
final_keys = {(int(s[u]), float(c_new[u]), tuple(r_new[u])) for u in range(40)}
assert final_keys == required
assert len({(float(c_new[u]), tuple(r_new[u])) for u in range(40)}) == 40
assert np.all(np.any(W1_new != 0, axis=1))
for u in range(40):
    for p in group:
        assert (int(s[u]), float(c_new[u]), tuple(r_new[u,p])) in final_keys
assert W1_new.shape == (40,13) and b1_new.shape == (40,)
assert np.isfinite(W1_new).all() and np.isfinite(b1_new).all()
assert max(np.max(np.abs(W1_new)), np.max(np.abs(b1_new))) <= 1e6

np.savez("/work/answer.npz", W1=W1_new, b1=b1_new)
print("Changed units:", changed)
print("Verified: nonzero rows, unique scale-free row/bias pairs, complete signed group orbits.")
print("Verified: all 36 intact units are bitwise unchanged.")
print("Saved /work/answer.npz; no network evaluations performed.")
