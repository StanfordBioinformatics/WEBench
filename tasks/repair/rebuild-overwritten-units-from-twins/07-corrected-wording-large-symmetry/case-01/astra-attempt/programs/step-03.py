# WHY: Repair only the six provably damaged units by completing scale-free orbits,
# then verify the task's structural guarantees using exact weight comparisons.
import numpy as np
from collections import defaultdict

d = np.load("/work/source_weights.npz")
A, b, a = d["W1"], d["b1"], d["W2"][0]
perms = [np.argmax(g, axis=0) for g in d["gens"]]
R, C = np.abs(a)[:, None] * A, np.abs(a) * b
assert np.all(a != 0)

def orbit(row):
    seen = {tuple(row)}
    todo = list(seen)
    while todo:
        t = todo.pop()
        for p in perms:
            q = tuple(t[i] for i in p)
            if q not in seen:
                seen.add(q)
                todo.append(q)
    return seen

classes = {}
unit_keys = []
for u in range(len(b)):
    orb = orbit(R[u])
    key = (int(np.sign(a[u])), float(C[u]), min(orb))
    unit_keys.append(key)
    if key not in classes:
        classes[key] = {"orbit": orb, "units": []}
    classes[key]["units"].append(u)

sign_counts = {s: int(np.sum(np.sign(a) == s)) for s in (-1, 1)}
forced = set()
reasons = {}
for key, info in classes.items():
    if len(info["orbit"]) > sign_counts[key[0]]:
        for u in info["units"]:
            forced.add(u)
            reasons[u] = "orbit exceeds number of available same-sign slots"

budget = int(d["num_damaged"][0])
for key, info in classes.items():
    if len(info["units"]) > budget and len(info["orbit"]) == sign_counts[key[0]]:
        for u in range(len(b)):
            if np.sign(a[u]) == key[0] and unit_keys[u] != key:
                forced.add(u)
                reasons[u] = "a necessarily surviving full-sign orbit occupies every same-sign slot"

damaged = sorted(forced)
assert damaged == [1, 5, 12, 16, 25, 34]
assert len(damaged) == budget

required = {}
for key, info in classes.items():
    retained = [u for u in info["units"] if u not in forced]
    if retained:
        required[key] = info
        assert len(retained) == len(info["units"])

missing = defaultdict(list)
for key, info in required.items():
    s, c, _ = key
    present = {tuple(R[u]) for u in info["units"]}
    for row in info["orbit"] - present:
        missing[s].append((c, row))

Anew, bnew = A.copy(), b.copy()
for s in (-1, 1):
    slots = [u for u in damaged if np.sign(a[u]) == s]
    replacements = sorted(missing[s])
    assert len(slots) == len(replacements)
    for u, (c, row) in zip(slots, replacements):
        Anew[u] = np.asarray(row, dtype=np.float64) / abs(a[u])
        bnew[u] = c / abs(a[u])
        print("Filled unit", u, "sign", s, "scale-free bias", c)

changed = np.flatnonzero(np.any(Anew != A, axis=1) | (bnew != b)).tolist()
assert changed == damaged
keep = [u for u in range(len(b)) if u not in forced]
assert np.array_equal(Anew[keep], A[keep])
assert np.array_equal(bnew[keep], b[keep])
assert np.all(np.any(Anew != 0, axis=1))

Rnew, Cnew = np.abs(a)[:, None] * Anew, np.abs(a) * bnew
unsigned = {(tuple(Rnew[u]), float(Cnew[u])) for u in range(len(b))}
assert len(unsigned) == len(b)
signed = {(int(np.sign(a[u])), tuple(Rnew[u]), float(Cnew[u])) for u in range(len(b))}
for u in range(len(b)):
    for p in perms:
        assert (int(np.sign(a[u])), tuple(Rnew[u][p]), float(Cnew[u])) in signed

assert Anew.dtype == bnew.dtype == np.dtype("float64")
assert np.all(np.isfinite(Anew)) and np.all(np.isfinite(bnew))
assert np.max(np.abs(Anew)) <= 1e6 and np.max(np.abs(bnew)) <= 1e6
np.savez("/work/answer.npz", W1=Anew, b1=bnew)

print("Forced damaged units:", damaged)
for u in damaged:
    print(u, reasons[u])
print("Verified: unchanged retained units, nonzero rows, distinct normalized units, exact generator closure.")
print("Completed orbit sizes:", sorted(len(info["orbit"]) for info in required.values()))
print("Saved /work/answer.npz")
