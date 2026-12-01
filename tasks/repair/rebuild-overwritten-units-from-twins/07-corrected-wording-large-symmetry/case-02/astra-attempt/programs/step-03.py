# WHY: Restore missing signed orbit members only in provably damaged slots and certify the structural guarantees exactly.
import numpy as np
import json
from collections import defaultdict

z = np.load("/work/source_weights.npz")
A = z["W1"].copy()
b = z["b1"].copy()
w = z["W2"][0]
group = np.load("/work/group.npy")
budget = int(z["num_damaged"][0])
R = np.abs(w)[:, None] * A
C = np.abs(w) * b

def orbit(row):
    return {tuple(row[p]) for p in group}

classes = {}
for u in range(len(b)):
    o = orbit(R[u])
    key = (int(np.sign(w[u])), float(C[u]), min(o))
    rec = classes.setdefault(key, {"units": [], "orbit": o})
    rec["units"].append(u)

damaged = []
proof = []
for (sign, bias, canonical), rec in classes.items():
    present = {tuple(R[u]) for u in rec["units"]}
    missing_count = len(rec["orbit"] - present)
    if missing_count > budget:
        damaged.extend(rec["units"])
        proof.append({
            "units": rec["units"], "orbit_size": len(rec["orbit"]),
            "present": len(present), "missing": missing_count
        })
damaged.sort()
assert damaged == [3, 20, 26, 33]
assert len(damaged) == budget
good = sorted(set(range(len(b))) - set(damaged))

missing_by_sign = defaultdict(list)
for (sign, bias, canonical), rec in classes.items():
    surviving = [u for u in rec["units"] if u in good]
    if not surviving:
        continue
    present = {tuple(R[u]) for u in surviving}
    for row in sorted(rec["orbit"] - present):
        missing_by_sign[sign].append((row, bias))

assignments = []
for sign in [-1, 1]:
    slots = [u for u in damaged if np.sign(w[u]) == sign]
    missing = sorted(missing_by_sign[sign])
    assert len(slots) == len(missing)
    for u, (row, bias) in zip(slots, missing):
        A[u] = np.asarray(row, dtype=np.float64) / abs(w[u])
        b[u] = bias / abs(w[u])
        assignments.append({"unit": u, "sign": sign, "scaled_bias": bias})

# Exact, weight-only certification of preservation and properties (a), (b), (c).
changed = np.flatnonzero(np.any(A != z["W1"], axis=1) | (b != z["b1"])).tolist()
assert changed == damaged
assert np.array_equal(A[good], z["W1"][good])
assert np.array_equal(b[good], z["b1"][good])
assert np.all(np.any(A != 0, axis=1))
assert np.all(np.isfinite(A)) and np.all(np.isfinite(b))
assert np.max(np.abs(A)) <= 1e6 and np.max(np.abs(b)) <= 1e6
assert A.dtype == b.dtype == np.dtype("float64")

R_new = np.abs(w)[:, None] * A
C_new = np.abs(w) * b
unsigned_keys = {(tuple(R_new[u]), float(C_new[u])) for u in range(len(b))}
assert len(unsigned_keys) == len(b)
signed_keys = {
    (int(np.sign(w[u])), tuple(R_new[u]), float(C_new[u]))
    for u in range(len(b))
}
for u in range(len(b)):
    for p in group:
        assert (int(np.sign(w[u])), tuple(R_new[u, p]), float(C_new[u])) in signed_keys

np.savez("/work/answer.npz", W1=A, b1=b)
audit = {
    "group_order": len(group),
    "forced_damage_proof": proof,
    "changed_units": changed,
    "assignments": assignments,
    "unchanged_units_preserved_exactly": True,
    "nonzero_rows": True,
    "unique_scale_free_row_bias_pairs": True,
    "complete_signed_orbits": True,
}
with open("/work/repair_audit.json", "w") as f:
    json.dump(audit, f, indent=2)
print(json.dumps(audit, indent=2))
for u in changed:
    print("Restored unit", u, "W1 =", A[u].tolist(), "b1 =", float(b[u]))
