# WHY: Repair only provably damaged units by exact signed-orbit completion, then verify the structural guarantees using weights alone.
import json
from collections import defaultdict
import numpy as np

d = np.load("/work/source_weights.npz")
A, b, v = d["W1"], d["b1"], d["W2"][0]
group = np.load("/work/group_permutations.npy")
R = A * np.abs(v)[:, None]
c = b * np.abs(v)
limit = int(d["num_damaged"][0])

orbits = defaultdict(list)
orbit_rows = {}
for i in range(len(b)):
    rows = sorted({tuple(R[i, p]) for p in group})
    key = (int(np.sign(v[i])), float(c[i]), rows[0])
    orbits[key].append(i)
    orbit_rows[key] = rows

damaged = []
for key, ids in orbits.items():
    present = {tuple(R[i]) for i in ids}
    deficit = len(orbit_rows[key]) - len(present)
    if deficit > limit:
        damaged.extend(ids)
damaged = sorted(damaged)
assert len(damaged) == limit
intact = sorted(set(range(len(b))) - set(damaged))

missing = {-1: [], 1: []}
for key, ids in orbits.items():
    if all(i in damaged for i in ids):
        continue
    assert all(i in intact for i in ids)
    present = {tuple(R[i]) for i in ids}
    for row in orbit_rows[key]:
        if row not in present:
            missing[key[0]].append((key[1], row))

Anew, bnew = A.copy(), b.copy()
assignments = []
for sign in (-1, 1):
    slots = [i for i in damaged if int(np.sign(v[i])) == sign]
    targets = sorted(missing[sign])
    assert len(slots) == len(targets)
    for i, (bias, row) in zip(slots, targets):
        Anew[i] = np.array(row, dtype=np.float64) / abs(v[i])
        bnew[i] = bias / abs(v[i])
        assignments.append({"unit": i, "sign": sign, "scale_free_bias": bias})
        assert np.array_equal(Anew[i] * abs(v[i]), np.array(row))
        assert bnew[i] * abs(v[i]) == bias

assert np.array_equal(Anew[intact], A[intact])
assert np.array_equal(bnew[intact], b[intact])
changed = np.flatnonzero(np.any(Anew != A, axis=1) | (bnew != b)).tolist()
assert changed == damaged
assert np.all(np.any(Anew != 0, axis=1))
assert np.isfinite(Anew).all() and np.isfinite(bnew).all()
assert np.max(np.abs(Anew)) <= 1e6 and np.max(np.abs(bnew)) <= 1e6

Rnew = Anew * np.abs(v)[:, None]
cnew = bnew * np.abs(v)
unsigned = {(float(cnew[i]), tuple(Rnew[i])) for i in range(len(b))}
assert len(unsigned) == len(b)
signed = {(int(np.sign(v[i])), float(cnew[i]), tuple(Rnew[i])) for i in range(len(b))}
for i in range(len(b)):
    for p in group:
        assert (int(np.sign(v[i])), float(cnew[i]), tuple(Rnew[i, p])) in signed

np.savez("/work/answer.npz", W1=Anew, b1=bnew)
report = {
    "group_order": len(group),
    "provably_damaged_units": damaged,
    "preserved_units": intact,
    "assignments": assignments,
    "verified": ["exact preservation", "nonzero rows", "distinct scale-free units",
                 "complete signed orbits", "shape and numeric limits"],
}
with open("/work/repair_verification.json", "w") as f:
    json.dump(report, f, indent=2)
print("Provably damaged and changed:", changed)
print("Intact units preserved exactly:", len(intact))
print("Assignments:", assignments)
print("Verified (a), (b), (c) exactly over all", len(group), "group elements.")
print("Maximum absolute incoming weight:", np.max(np.abs(Anew)))
print("Maximum absolute bias:", np.max(np.abs(bnew)))
print("Saved /work/answer.npz")
