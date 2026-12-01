# WHY: Enumerate exact signed scale-free orbits and identify units impossible to retain within five repairs.
import numpy as np
from collections import defaultdict

d = np.load("/work/given.npz")
A, b, v = d["W1"], d["b1"], d["W2"][0]
R, C = np.abs(v[:, None])*A, np.abs(v)*b
P = d["gens"][0]
I = np.eye(A.shape[1])
powers = [I]
Q = P.copy()
while not np.array_equal(Q, I):
    assert not any(np.array_equal(Q, T) for T in powers)
    powers.append(Q)
    Q = Q @ P
    assert len(powers) < 10000
print("Group order:", len(powers))

classes = {}
for u in range(len(v)):
    rows = sorted({tuple(R[u] @ T) for T in powers})
    key = (int(np.sign(v[u])), float(C[u]), rows[0])
    if key not in classes:
        classes[key] = {"rows": rows, "units": []}
    classes[key]["units"].append(u)

budget = int(d["num_damaged"][0])
forced = []
missing_R, missing_C, missing_S = [], [], []
for k, (key, rec) in enumerate(classes.items()):
    observed = {tuple(R[u]) for u in rec["units"]}
    absent = [r for r in rec["rows"] if r not in observed]
    impossible = len(absent) > budget
    print(f"orbit {k}: sign={key[0]:+d}, bias={key[1]}, "
          f"size={len(rec['rows'])}, units={rec['units']}, "
          f"missing={len(absent)}, forced_damaged={impossible}")
    if impossible:
        forced.extend(rec["units"])
    else:
        for r in absent:
            missing_R.append(r)
            missing_C.append(key[1])
            missing_S.append(key[0])

forced = np.array(sorted(forced), dtype=int)
print("Forced damaged indices:", forced.tolist())
print("Missing members of remaining orbits:", len(missing_R))
print("Damaged output signs:", np.sign(v[forced]).astype(int).tolist())
print("Required output signs:", missing_S)
assert len(forced) == budget
assert len(missing_R) == budget
np.savez("/work/orbit_analysis.npz",
         damaged=forced,
         missing_R=np.asarray(missing_R, dtype=np.float64),
         missing_C=np.asarray(missing_C, dtype=np.float64),
         missing_S=np.asarray(missing_S, dtype=int),
         powers=np.asarray(powers))
