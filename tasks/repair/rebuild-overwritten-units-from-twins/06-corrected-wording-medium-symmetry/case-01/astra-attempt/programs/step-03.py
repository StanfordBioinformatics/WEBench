# WHY: Compute exact weight-space orbit closure and deficits, preserving output-weight signs and scale-free biases.
import numpy as np
from collections import defaultdict
D = np.load("/work/given.npz")
A, b, v, P = D["W1"], D["b1"], D["W2"][0], D["gens"][0]
R, C = np.abs(v)[:,None]*A, np.abs(v)*b
I = np.eye(16)
powers = [I]
Q = I @ P
while not np.array_equal(Q, I):
    powers.append(Q)
    Q = Q @ P
    assert len(powers) < 10000
print("Group order:", len(powers))

orbits = {}
for u in range(len(b)):
    rows = sorted(set(tuple(R[u] @ Q) for Q in powers))
    key = (int(np.sign(v[u])), float(C[u]), rows[0])
    if key not in orbits:
        orbits[key] = {"rows": rows, "units": []}
    orbits[key]["units"].append(u)
for j, (key, orbit) in enumerate(orbits.items()):
    observed = {tuple(R[u]) for u in orbit["units"]}
    missing = [row for row in orbit["rows"] if row not in observed]
    print("Orbit", j, "sign", key[0], "bias", key[1],
          "size", len(orbit["rows"]), "units", orbit["units"],
          "missing", len(missing))
    if len(missing) <= 4:
        for row in missing:
            print("  Missing row:", row)
print("Zero output weights:", np.flatnonzero(v == 0).tolist())
print("Zero incoming rows:", np.flatnonzero(np.all(A == 0, axis=1)).tolist())
