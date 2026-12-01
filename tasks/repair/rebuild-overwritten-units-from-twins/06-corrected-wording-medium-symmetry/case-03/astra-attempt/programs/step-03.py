# WHY: Complete the surviving permutation orbits, changing only the five provably damaged units.
import numpy as np
import pickle
from collections import Counter

z = np.load("/work/given.npz")
A0, b0, a = z["W1"], z["b1"], z["W2"][0]
R0 = np.abs(a)[:, None] * A0
C0 = np.abs(a) * b0
budget = int(z["num_damaged"][0])
with open("/work/orbits.pkl", "rb") as f:
    powers, summary = pickle.load(f)

damaged = []
for key, us, rows in summary:
    present = {tuple(R0[u]) for u in us}
    if len(rows) - len(present) > budget:
        damaged.extend(us)
damaged = sorted(damaged)
assert damaged == [19, 21, 23, 34, 39]
assert len(damaged) == budget
intact = [u for u in range(len(a)) if u not in damaged]

targets = []
for orbit_id, (key, us, rows) in enumerate(summary):
    kept = [u for u in us if u in intact]
    if not kept:
        continue
    present = {tuple(R0[u]) for u in kept}
    for row in rows:
        if row not in present:
            ref = kept[0]
            power_id = next(j for j, P in enumerate(powers)
                            if tuple(R0[ref] @ P) == row)
            targets.append({
                "sign": key[0], "bias": key[1], "row": np.array(row),
                "orbit": orbit_id, "reference": ref, "power": power_id
            })
assert len(targets) == budget
assert Counter(t["sign"] for t in targets) == Counter(int(np.sign(a[u])) for u in damaged)

A, b = A0.copy(), b0.copy()
for u in damaged:
    j = next(j for j, t in enumerate(targets) if t["sign"] == int(np.sign(a[u])))
    t = targets.pop(j)
    A[u] = t["row"] / abs(a[u])
    b[u] = t["bias"] / abs(a[u])
    print(f"repair unit {u}: orbit {t['orbit']}, "
          f"scale-free member from unit {t['reference']} times P^{t['power']}, "
          f"scale-free bias {t['bias']}")
assert not targets

# Exact, weight-only certificates for the repair.
assert np.all(a != 0)
assert np.all(np.any(A != 0, axis=1))
assert np.array_equal(A[intact].view(np.uint64), A0[intact].view(np.uint64))
assert np.array_equal(b[intact].view(np.uint64), b0[intact].view(np.uint64))
changed = np.flatnonzero(np.any(A != A0, axis=1) | (b != b0)).tolist()
assert changed == damaged
R, C = np.abs(a)[:, None] * A, np.abs(a) * b
unsigned = {(float(C[u]), tuple(R[u])) for u in range(len(a))}
assert len(unsigned) == len(a)
signed = {(int(np.sign(a[u])), float(C[u]), tuple(R[u])) for u in range(len(a))}
for u in range(len(a)):
    for P in powers:
        assert (int(np.sign(a[u])), float(C[u]), tuple(R[u] @ P)) in signed
assert A.dtype == b.dtype == np.dtype("float64")
assert np.isfinite(A).all() and np.isfinite(b).all()
assert np.max(np.abs(A)) <= 1e6 and np.max(np.abs(b)) <= 1e6
np.savez("/work/answer.npz", W1=A, b1=b)
saved = np.load("/work/answer.npz")
assert set(saved.files) == {"W1", "b1"}
assert np.array_equal(saved["W1"], A) and np.array_equal(saved["b1"], b)
print("Changed units:", changed)
print("Verified: untouched units bitwise identical; nonzero rows; unique scale-free units; complete signed orbits.")
print("Maximum magnitudes:", np.max(np.abs(A)), np.max(np.abs(b)))
print("Saved /work/answer.npz")
