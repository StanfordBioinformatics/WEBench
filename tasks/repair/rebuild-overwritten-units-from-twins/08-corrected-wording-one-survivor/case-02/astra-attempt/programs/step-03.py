# WHY: Complete the surviving symmetry orbits using only the six provably damaged units, then verify the required weight properties exactly.
import numpy as np
from collections import defaultdict

group = np.load("/work/orbit_analysis.npz")["group"]
old_W1 = W["W1"]
old_b1 = W["b1"]
scales = np.abs(W["W2"][0])
signs = np.sign(W["W2"][0]).astype(int)
r = scales[:,None] * old_W1
c = scales * old_b1
budget = int(W["num_damaged"][0])

def orbit(row):
    return {tuple(row[p]) for p in group}

observed = {
    (int(signs[u]), float(c[u]), tuple(r[u]))
    for u in range(34)
}
damaged = []
for u in range(34):
    absent = sum(
        (int(signs[u]), float(c[u]), row) not in observed
        for row in orbit(r[u])
    )
    if absent > budget:
        damaged.append(u)
assert damaged == [3, 6, 15, 17, 26, 33]
assert len(damaged) == budget
intact = [u for u in range(34) if u not in damaged]

intact_keys = {
    (int(signs[u]), float(c[u]), tuple(r[u]))
    for u in intact
}
required = set()
for u in intact:
    required.update(
        (int(signs[u]), float(c[u]), row)
        for row in orbit(r[u])
    )
missing = sorted(required - intact_keys)
assert len(missing) == budget

new_W1 = old_W1.copy()
new_b1 = old_b1.copy()
for sign in [-1, 1]:
    slots = [u for u in damaged if signs[u] == sign]
    targets = [key for key in missing if key[0] == sign]
    assert len(slots) == len(targets)
    for u, (_, bias, row) in zip(slots, targets):
        new_W1[u] = np.asarray(row, dtype=np.float64) / scales[u]
        new_b1[u] = bias / scales[u]
        print("Repaired unit", u, "sign", sign, "scale-free bias", bias,
              "scale-free row", row)

# Exact structural checks; these do not run the network on any input.
new_r = scales[:,None] * new_W1
new_c = scales * new_b1
new_keys = {
    (int(signs[u]), float(new_c[u]), tuple(new_r[u]))
    for u in range(34)
}
assert np.all(np.any(new_W1 != 0, axis=1))
assert len({(float(new_c[u]), tuple(new_r[u])) for u in range(34)}) == 34
assert new_keys == required
for u in range(34):
    for row in orbit(new_r[u]):
        assert (int(signs[u]), float(new_c[u]), row) in new_keys
assert np.array_equal(new_W1[intact], old_W1[intact])
assert np.array_equal(new_b1[intact], old_b1[intact])
changed = np.flatnonzero(
    np.any(new_W1 != old_W1, axis=1) | (new_b1 != old_b1)
).tolist()
assert changed == damaged
assert new_W1.dtype == np.float64 and new_b1.dtype == np.float64
assert np.isfinite(new_W1).all() and np.isfinite(new_b1).all()
assert np.max(np.abs(new_W1)) <= 1e6
assert np.max(np.abs(new_b1)) <= 1e6

np.savez("/work/answer.npz", W1=new_W1, b1=new_b1)
print("Changed units:", changed)
print("Exact nonzero-row, uniqueness, orbit-closure, and preservation checks passed.")
print("Maximum magnitudes:", np.max(np.abs(new_W1)), np.max(np.abs(new_b1)))
print("Saved /work/answer.npz")
