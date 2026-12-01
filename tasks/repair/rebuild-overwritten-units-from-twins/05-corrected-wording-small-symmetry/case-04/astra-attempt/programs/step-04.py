# WHY: Certify the unique maximal unchanged support from weight orbits, then restore missing orbit members.
import json
import numpy as np

D = np.load("/work/given.npz")
A, b, v = D["W1"], D["b1"], D["W2"][0]
with open("/work/orbits.json") as f:
    orbits = json.load(f)

selected = []
total_kept = 0
for sign in [-1, 1]:
    ids = [i for i, o in enumerate(orbits) if o["sign"] == sign]
    capacity = int(np.sum(np.sign(v) == sign))
    best, winners = -1, []
    for mask in range(1 << len(ids)):
        chosen = [ids[j] for j in range(len(ids)) if (mask >> j) & 1]
        size = sum(len(orbits[i]["rows"]) for i in chosen)
        if size > capacity:
            continue
        kept = sum(len(orbits[i]["units"]) for i in chosen)
        if kept > best:
            best, winners = kept, [chosen]
        elif kept == best:
            winners.append(chosen)
    print(f"Sign {sign:+d}: capacity={capacity}, maximum retained={best}, "
          f"maximizing selections={len(winners)}, selected={winners}")
    assert len(winners) == 1
    selected.extend(winners[0])
    total_kept += best

assert total_kept == 39 - int(D["num_damaged"][0])
keep = sorted(u for i in selected for u in orbits[i]["units"])
damaged = sorted(set(range(39)) - set(keep))
assert len(keep) == len(set(keep))
print("Uniquely forced damaged indices:", damaged)

new_A, new_b = A.copy(), b.copy()
assignments = []
for sign in [-1, 1]:
    slots = [u for u in damaged if np.sign(v[u]) == sign]
    missing = [(i, row, orbits[i]["bias"])
               for i in selected if orbits[i]["sign"] == sign
               for row in orbits[i]["missing"]]
    assert len(slots) == len(missing)
    for u, (i, row, bias) in zip(slots, missing):
        new_A[u] = np.array(row, dtype=np.float64) / abs(v[u])
        new_b[u] = bias / abs(v[u])
        assignments.append((u, i, bias))
print("Assignments (unit, target orbit, scale-free bias):", assignments)

# Exact checks of the structural guarantees and unchanged support.
assert np.array_equal(new_A[keep], A[keep])
assert np.array_equal(new_b[keep], b[keep])
changed = np.flatnonzero(np.any(new_A != A, axis=1) | (new_b != b)).tolist()
assert changed == damaged
assert np.all(np.any(new_A != 0, axis=1))
assert np.isfinite(new_A).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_A)) <= 1e6 and np.max(np.abs(new_b)) <= 1e6

R = np.abs(v)[:, None] * new_A
C = np.abs(v) * new_b
unsigned = {(tuple(R[u]), float(C[u])) for u in range(39)}
assert len(unsigned) == 39
signed = {(int(np.sign(v[u])), tuple(R[u]), float(C[u])) for u in range(39)}
for P in D["gens"]:
    p = np.argmax(P, axis=0)
    for u in range(39):
        assert (int(np.sign(v[u])), tuple(R[u, p]), float(C[u])) in signed
target = {(orbits[i]["sign"], tuple(row), orbits[i]["bias"])
          for i in selected for row in orbits[i]["rows"]}
assert signed == target

np.savez("/work/answer.npz", W1=new_A, b1=new_b)
print("Saved /work/answer.npz")
print("Verified: exactly six changed rows, nonzero rows, unique scale-free pairs, "
      "exact signed generator closure.")
print("Maximum magnitudes:", np.max(np.abs(new_A)), np.max(np.abs(new_b)))
