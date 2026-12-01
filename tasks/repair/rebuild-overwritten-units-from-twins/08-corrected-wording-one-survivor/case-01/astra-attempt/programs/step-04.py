# WHY: orbit_repair — identify necessarily damaged units, fill missing scale-free orbit members, and verify all guarantees using weights only.
import numpy as np
import json
from collections import Counter

z = np.load("/work/given.npz")
A, b, out = z["W1"], z["b1"], z["W2"][0]
group = np.load("/work/group.npz")["perms"]
R = np.abs(out[:, None]) * A
C = np.abs(out) * b
signs = np.sign(out).astype(int)
sign_counts = Counter(signs.tolist())

def orbit(row):
    return {tuple(row[p]) for p in group}

damaged = [
    u for u in range(len(b))
    if len(orbit(R[u])) > sign_counts[int(signs[u])]
]
assert len(damaged) == int(z["num_damaged"][0]) == 8
intact = [u for u in range(len(b)) if u not in damaged]
print("Necessarily damaged units:", damaged)

required = set()
observed = set()
for u in intact:
    s, c = int(signs[u]), float(C[u])
    observed.add((s, c, tuple(R[u])))
    required.update((s, c, row) for row in orbit(R[u]))
assert len(observed) == len(intact)
assert len(required) == len(b)
missing = sorted(required - observed)
assert len(missing) == len(damaged)
assert Counter(s for s, c, row in missing) == Counter(int(signs[u]) for u in damaged)

new_A, new_b = A.copy(), b.copy()
assignments = []
for s in sorted(set(signs.tolist())):
    slots = [u for u in damaged if signs[u] == s]
    features = [item for item in missing if item[0] == s]
    assert len(slots) == len(features)
    for u, (_, c, row) in zip(slots, features):
        new_A[u] = np.asarray(row, dtype=np.float64) / abs(out[u])
        new_b[u] = c / abs(out[u])
        assignments.append({"unit": u, "scale_free_bias": c, "scale_free_row": list(row)})

new_R = np.abs(out[:, None]) * new_A
new_C = np.abs(out) * new_b
actual = {
    (int(signs[u]), float(new_C[u]), tuple(new_R[u]))
    for u in range(len(b))
}
assert actual == required
assert np.all(np.any(new_A != 0, axis=1))
assert len({(float(new_C[u]), tuple(new_R[u])) for u in range(len(b))}) == len(b)
for s, c, row in actual:
    for p in group:
        assert (s, c, tuple(np.asarray(row)[p])) in actual

assert np.array_equal(new_A[intact], A[intact])
assert np.array_equal(new_b[intact], b[intact])
changed = np.flatnonzero(np.any(new_A != A, axis=1) | (new_b != b)).tolist()
assert changed == damaged
assert new_A.dtype == new_b.dtype == np.float64
assert np.isfinite(new_A).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_A)) <= 1e6 and np.max(np.abs(new_b)) <= 1e6

np.savez("/work/answer.npz", W1=new_A, b1=new_b)
report = {
    "damaged": damaged,
    "group_size": len(group),
    "required_units": len(required),
    "missing_members": len(missing),
    "assignments": assignments,
    "exact_weight_checks_passed": True,
}
with open("/work/repair_report.json", "w") as f:
    json.dump(report, f, indent=2)
print("Changed units:", changed)
print("Complete orbit members:", len(required))
print("Inserted members by scale-free bias:", dict(Counter(c for s,c,row in missing)))
print("Exact nonzero-row, uniqueness, orbit-closure, and untouched-unit checks passed.")
print("Maximum magnitudes:", np.max(np.abs(new_A)), np.max(np.abs(new_b)))
print("Saved /work/answer.npz")
