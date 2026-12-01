# WHY: Certify the damaged slots from necessary orbit constraints, repair them, and verify properties (a)-(c).
import numpy as np
from collections import deque

scale = np.abs(W["W2"][0])
sign = np.sign(W["W2"][0]).astype(int)
R = scale[:, None] * W["W1"]
C = scale * W["b1"]
budget = int(W["num_damaged"][0])

perms = [tuple(np.argmax(g, axis=0)) for g in W["gens"]]
identity = tuple(range(18))
group = {identity}
queue = deque([identity])
while queue:
    p = queue.popleft()
    for q in perms:
        pq = tuple(p[j] for j in q)
        if pq not in group:
            group.add(pq)
            queue.append(pq)
group = sorted(group)

orbit_dict = {}
for u in range(29):
    rows = sorted({tuple(R[u, list(p)]) for p in group})
    key = (int(sign[u]), float(C[u]), rows[0])
    if key not in orbit_dict:
        orbit_dict[key] = dict(sign=int(sign[u]), bias=float(C[u]), rows=rows, units=[])
    orbit_dict[key]["units"].append(u)
orbits = list(orbit_dict.values())
for o in orbits:
    present = {tuple(R[u]) for u in o["units"]}
    assert len(present) == len(o["units"])
    o["missing"] = [r for r in o["rows"] if r not in present]

# Any feasible original must include or exclude each entire observed orbit.
# Exclusion forces changes to all its observed slots.
# Inclusion requires a changed slot for each member absent from the given arrays.
# These are necessary bounds even if wholly new orbits are allowed.
possible = []
for mask in range(1 << len(orbits)):
    excluded_slots = [
        u for j, o in enumerate(orbits) if not (mask >> j) & 1
        for u in o["units"]
    ]
    required_missing = sum(
        len(o["missing"]) for j, o in enumerate(orbits) if (mask >> j) & 1
    )
    if len(excluded_slots) <= budget and required_missing <= budget:
        possible.append((mask, sorted(excluded_slots), required_missing))
print("Repair-certificate: possible inclusion patterns:", len(possible))
assert len(possible) == 1
mask, damaged, missing_count = possible[0]
print("Forced damaged indices (zero-based):", damaged)
print("Required missing members:", missing_count)
assert damaged == [15, 17, 23, 24]
assert len(damaged) == missing_count == budget

W1 = np.array(W["W1"], dtype=np.float64, copy=True)
b1 = np.array(W["b1"], dtype=np.float64, copy=True)
unused = set(damaged)
assignments = []
for j, o in enumerate(orbits):
    if not (mask >> j) & 1:
        continue
    for row in o["missing"]:
        slots = sorted(u for u in unused if sign[u] == o["sign"])
        assert slots
        u = slots[0]
        W1[u] = np.array(row, dtype=np.float64) / scale[u]
        b1[u] = o["bias"] / scale[u]
        unused.remove(u)
        assignments.append((u, j, o["bias"]))
assert not unused
print("Assignments (slot, orbit, scale-free bias):", assignments)

changed = np.flatnonzero(np.any(W1 != W["W1"], axis=1) | (b1 != W["b1"]))
assert np.array_equal(changed, damaged)
intact = np.array([u for u in range(29) if u not in damaged])
assert W1[intact].tobytes() == W["W1"][intact].tobytes()
assert b1[intact].tobytes() == W["b1"][intact].tobytes()
assert np.all(np.any(W1 != 0, axis=1))  # (a)

RR = scale[:, None] * W1
CC = scale * b1
unsigned_keys = [(tuple(RR[u]), float(CC[u])) for u in range(29)]
assert len(set(unsigned_keys)) == 29  # (b)
signed_keys = {(int(sign[u]), tuple(RR[u]), float(CC[u])) for u in range(29)}
for u in range(29):
    for p in group:
        assert (int(sign[u]), tuple(RR[u, list(p)]), float(CC[u])) in signed_keys  # (c)

assert W1.shape == (29, 18) and b1.shape == (29,)
assert np.all(np.isfinite(W1)) and np.all(np.isfinite(b1))
assert max(np.max(np.abs(W1)), np.max(np.abs(b1))) <= 1e6
np.savez("/work/answer.npz", W1=W1, b1=b1)
print("Exact verification passed: only forced damaged slots changed; (a), (b), (c) hold.")
print("Saved /work/answer.npz. No network outputs or activations were computed.")
