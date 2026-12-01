# WHY: Certify the damaged indices from orbit constraints, fill missing orbit members,
# and verify the repaired weights exactly without running any network.
import numpy as np
from itertools import combinations
from collections import defaultdict

analysis = np.load("/work/orbit_analysis.npz")
group = analysis["group"]
r, c, signs = analysis["r"], analysis["c"], analysis["signs"]
W1 = np.array(W["W1"], dtype=np.float64, copy=True)
b1 = np.array(W["b1"], dtype=np.float64, copy=True)
a = np.abs(np.asarray(W["W2"])[0])

buckets = defaultdict(list)
orbit_rows = {}
for u in range(36):
    orbit = {tuple(r[u, p]) for p in group}
    key = (int(signs[u]), float(c[u]), min(orbit))
    buckets[key].append(u)
    orbit_rows[key] = orbit

records = [
    (sum(1 << u for u in units), len(orbit_rows[key]))
    for key, units in buckets.items()
]
initial_closure = sum(size for mask, size in records)
feasible = []
for damaged in combinations(range(36), 4):
    mask = sum(1 << u for u in damaged)
    required_count = initial_closure - sum(
        size for member_mask, size in records
        if member_mask & mask == member_mask
    )
    if required_count <= 36:
        feasible.append(damaged)
print("Initial signed orbit closure size:", initial_closure)
print("Damage sets of size 4 allowing closure within 36 units:", feasible)
assert feasible == [(11, 13, 28, 33)]
damaged = feasible[0]
intact = [u for u in range(36) if u not in damaged]

def unit_key(u):
    return (int(signs[u]), float(c[u]), tuple(r[u]))

retained = {unit_key(u) for u in intact}
required = {
    (int(signs[u]), float(c[u]), tuple(r[u, p]))
    for u in intact for p in group
}
missing = sorted(required - retained)
assert len(required) == 36
assert len(missing) == 4
available = list(damaged)
for sign, bias, row in missing:
    u = next(u for u in available if signs[u] == sign)
    available.remove(u)
    W1[u] = np.array(row, dtype=np.float64) / a[u]
    b1[u] = bias / a[u]
    print("Repaired unit", u, "with scale-free bias", bias, "and sign", sign)
assert not available

# Check every unchanged unit entry exactly.
changed = np.flatnonzero(
    np.any(W1 != W["W1"], axis=1) | (b1 != W["b1"])
)
assert np.array_equal(changed, np.array(damaged))
assert np.array_equal(W1[intact], W["W1"][intact])
assert np.array_equal(b1[intact], W["b1"][intact])

# Check (a): each incoming row is nonzero.
assert np.all(np.any(W1 != 0, axis=1))
rr = a[:, None] * W1
cc = a * b1

# Check (b): scale-free row/bias pairs are globally distinct.
pairs = {(float(cc[u]), tuple(rr[u])) for u in range(36)}
assert len(pairs) == 36

# Check (c): signed scale-free units form complete group orbits.
signed_pairs = {
    (int(signs[u]), float(cc[u]), tuple(rr[u])) for u in range(36)
}
assert signed_pairs == required
for u in range(36):
    for p in group:
        assert (int(signs[u]), float(cc[u]), tuple(rr[u, p])) in signed_pairs

assert np.all(np.isfinite(W1)) and np.all(np.isfinite(b1))
assert np.max(np.abs(W1)) <= 1e6 and np.max(np.abs(b1)) <= 1e6
np.savez("/work/answer.npz", W1=W1, b1=b1)
print("Changed units:", changed.tolist())
print("Exact checks (a), (b), (c) passed.")
print("Saved /work/answer.npz; maximum magnitudes:",
      np.max(np.abs(W1)), np.max(np.abs(b1)))
