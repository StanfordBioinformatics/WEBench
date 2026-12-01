# WHY: Restore missing orbit members in the four forced-damaged slots and verify exact structural guarantees.
import numpy as np
import pickle

z = np.load("/work/given.npz")
A0, b0, v = z["W1"], z["b1"], z["W2"][0]
budget = int(z["num_damaged"][0])
with open("/work/orbits.pkl", "rb") as f:
    data = pickle.load(f)
catalog, keys = data["catalog"], data["keys"]
observed = set(keys)

forced = sorted(
    u
    for g in catalog
    if len(set(g["orbit"]) - observed) > budget
    for u in g["units"]
)
assert forced == [6, 7, 21, 23]
assert len(forced) == budget

kept = [u for u in range(len(b0)) if u not in forced]
kept_keys = {keys[u] for u in kept}
required = set()
for g in catalog:
    if any(u in kept for u in g["units"]):
        required.update(g["orbit"])
missing = required - kept_keys
assert len(missing) == budget

# Assign each missing member to a damaged slot of the same output sign.
# Positive rescaling by |W2| preserves its signed ReLU contribution.
assignment = {6: 1, 7: 0, 21: 5, 23: 2}
A, b = A0.copy(), b0.copy()
assigned = set()
for u, group_index in assignment.items():
    options = set(catalog[group_index]["orbit"]) - kept_keys
    assert len(options) == 1
    k = options.pop()
    assert k in missing and k not in assigned
    assert k[0] == int(np.sign(v[u]))
    A[u] = np.asarray(k[2:], dtype=np.float64) / abs(v[u])
    b[u] = k[1] / abs(v[u])
    assigned.add(k)
    print("Restored unit", u, "from orbit", group_index,
          "scaled bias", k[1])
assert assigned == missing

# Verify unchanged intact units byte-for-byte.
assert A[kept].tobytes() == A0[kept].tobytes()
assert b[kept].tobytes() == b0[kept].tobytes()
changed = np.flatnonzero(np.any(A != A0, axis=1) | (b != b0)).tolist()
assert changed == forced

R = np.abs(v)[:, None] * A
c = np.abs(v) * b
repaired_keys = {
    (int(np.sign(v[u])), float(c[u]), *map(float, R[u]))
    for u in range(len(b))
}

# Properties (a), (b), and (c), checked exactly.
assert np.all(np.any(A != 0, axis=1))
assert len({(float(c[u]), *map(float, R[u]))
            for u in range(len(b))}) == len(b)
assert repaired_keys == required
for P in z["gens"]:
    for u in range(len(b)):
        target = (int(np.sign(v[u])), float(c[u]), *map(float, R[u] @ P))
        assert target in repaired_keys

assert A.dtype == np.float64 and b.dtype == np.float64
assert np.all(np.isfinite(A)) and np.all(np.isfinite(b))
assert max(np.max(np.abs(A)), np.max(np.abs(b))) <= 1e6
np.savez("/work/answer.npz", W1=A, b1=b)

print("Changed units:", changed)
print("Exact nonzero-row, uniqueness, and orbit-closure checks: passed")
print("All other units unchanged byte-for-byte.")
print("Saved /work/answer.npz; no network evaluations performed.")
