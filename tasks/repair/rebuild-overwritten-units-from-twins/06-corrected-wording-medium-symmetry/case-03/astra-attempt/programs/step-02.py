# WHY: Find exact hidden-unit orbits and their missing members using only weight comparisons.
import numpy as np
from collections import defaultdict
z = np.load("/work/given.npz")
A, b, a, P = z["W1"], z["b1"], z["W2"][0], z["gens"][0]
R = np.abs(a)[:, None] * A
C = np.abs(a) * b
I = np.eye(P.shape[0])
powers = [I]
Q = P.copy()
while not np.array_equal(Q, I):
    assert len(powers) < 1000
    powers.append(Q.copy())
    Q = Q @ P
print("group order:", len(powers))
groups = defaultdict(list)
orbrows = {}
for u in range(len(a)):
    rows = sorted(set(tuple(R[u] @ Q) for Q in powers))
    key = (int(np.sign(a[u])), float(C[u]), rows[0])
    groups[key].append(u)
    orbrows[key] = rows
summary = []
for k, (key, us) in enumerate(sorted(groups.items(), key=lambda kv: min(kv[1]))):
    rows = orbrows[key]
    observed = [tuple(R[u]) for u in us]
    missing = [r for r in rows if r not in observed]
    print(f"orbit {k}: sign={key[0]:+d}, bias={key[1]}, size={len(rows)}, units={us}, "
          f"distinct_present={len(set(observed))}, missing={len(missing)}")
    summary.append((key, us, rows))
print("cross-orbit sorted-row matches:")
for u in range(len(a)):
    for v in range(u):
        if C[u] == C[v] and sorted(R[u]) == sorted(R[v]):
            ku = (int(np.sign(a[u])), float(C[u]), min(tuple(R[u] @ Q) for Q in powers))
            kv = (int(np.sign(a[v])), float(C[v]), min(tuple(R[v] @ Q) for Q in powers))
            if ku != kv:
                print(u, v, "signs", np.sign(a[u]), np.sign(a[v]), "bias", C[u])
import pickle
with open("/work/orbits.pkl", "wb") as f:
    pickle.dump((powers, summary), f)
