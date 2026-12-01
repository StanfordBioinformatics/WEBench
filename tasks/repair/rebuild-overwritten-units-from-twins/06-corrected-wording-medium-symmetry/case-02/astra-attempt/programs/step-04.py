# WHY: Repair only the four provably damaged units by completing exact signed weight orbits, then verify guarantees (a)-(c).
import numpy as np
from collections import defaultdict

D = np.load("/work/source_weights.npz")
A, b, v = D["W1"], D["b1"], D["W2"][0]
G = D["gens"][0]
budget = int(D["num_damaged"][0])
I = np.eye(A.shape[1], dtype=np.float64)
powers = [I]
P = G.copy()
while not np.array_equal(P, I):
    powers.append(P.copy())
    P = P @ G

R = np.abs(v)[:, None] * A
C = np.abs(v) * b
groups = defaultdict(list)
states_by_key = {}
for u in range(len(v)):
    states = sorted({tuple(R[u] @ P) for P in powers})
    key = (int(np.sign(v[u])), float(C[u]), states[0])
    groups[key].append(u)
    states_by_key[key] = states

damaged = []
targets = []
for key, units in sorted(groups.items(), key=lambda item: min(item[1])):
    present = {tuple(R[u]) for u in units}
    missing = [r for r in states_by_key[key] if r not in present]
    if len(missing) > budget:
        damaged.extend(units)
    else:
        targets.extend((key[0], key[1], np.array(r, dtype=np.float64)) for r in missing)

damaged.sort()
assert damaged == [12, 15, 19, 31]
assert len(damaged) == len(targets) == budget
repaired_A, repaired_b = A.copy(), b.copy()
unused = damaged.copy()
for sign, bias, row in targets:
    eligible = [u for u in unused if int(np.sign(v[u])) == sign]
    assert eligible
    u = eligible[0]
    unused.remove(u)
    repaired_A[u] = row / abs(v[u])
    repaired_b[u] = bias / abs(v[u])
    print(f"Unit {u}: sign {sign:+d}, scale-free bias {bias}, stored bias {repaired_b[u]}")
assert not unused

changed = np.flatnonzero(np.any(repaired_A != A, axis=1) | (repaired_b != b))
assert np.array_equal(changed, damaged)
intact = [u for u in range(len(v)) if u not in damaged]
assert np.array_equal(repaired_A[intact], A[intact])
assert np.array_equal(repaired_b[intact], b[intact])

RR = np.abs(v)[:, None] * repaired_A
CC = np.abs(v) * repaired_b
assert np.all(np.any(repaired_A != 0, axis=1))
unsigned_keys = {(tuple(RR[u]), float(CC[u])) for u in range(len(v))}
assert len(unsigned_keys) == len(v)
signed_keys = {(int(np.sign(v[u])), tuple(RR[u]), float(CC[u])) for u in range(len(v))}
for u in range(len(v)):
    for P in powers:
        assert (int(np.sign(v[u])), tuple(RR[u] @ P), float(CC[u])) in signed_keys

assert repaired_A.dtype == repaired_b.dtype == np.dtype("float64")
assert np.all(np.isfinite(repaired_A)) and np.all(np.isfinite(repaired_b))
assert max(np.max(np.abs(repaired_A)), np.max(np.abs(repaired_b))) <= 1e6
np.savez("/work/answer.npz", W1=repaired_A, b1=repaired_b)

print("Changed units:", changed.tolist())
print("All 31 other units unchanged.")
print("Exact checks passed: nonzero rows, unique scale-free row/bias pairs, and all 35 x 8 signed orbit memberships.")
print("Maximum magnitude:", max(np.max(np.abs(repaired_A)), np.max(np.abs(repaired_b))))
print("Saved /work/answer.npz; no network evaluations performed.")
