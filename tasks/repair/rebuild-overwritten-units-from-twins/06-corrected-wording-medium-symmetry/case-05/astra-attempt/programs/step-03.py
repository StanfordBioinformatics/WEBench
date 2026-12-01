# WHY: Compute exact scale-free row orbits and deficits using only weight permutations.
import numpy as np

z = np.load("/work/given.npz")
A, b, v, P = z["W1"], z["b1"], z["W2"][0], z["gens"][0]
R, c = np.abs(v)[:, None] * A, np.abs(v) * b
n, d = A.shape

powers = [np.eye(d, dtype=np.float64)]
Q = P.copy()
while not np.array_equal(Q, powers[0]):
    assert len(powers) < 10000
    powers.append(Q.copy())
    Q = Q @ P
print("Group order:", len(powers))

def orbit(row, bias, sign):
    return sorted({(int(sign), float(bias), *map(float, row @ Q)) for Q in powers})

keys = [(int(np.sign(v[u])), float(c[u]), *map(float, R[u])) for u in range(n)]
groups = {}
for u in range(n):
    orb = orbit(R[u], c[u], np.sign(v[u]))
    canon = orb[0]
    if canon not in groups:
        groups[canon] = {"orbit": orb, "units": []}
    groups[canon]["units"].append(u)

catalog = []
np.set_printoptions(linewidth=220, precision=12)
for i, g in enumerate(groups.values()):
    present = {keys[u] for u in g["units"]}
    missing = [k for k in g["orbit"] if k not in present]
    print("\nOrbit", i, "sign", g["orbit"][0][0],
          "scaled bias", g["orbit"][0][1],
          "size", len(g["orbit"]), "units", g["units"],
          "missing", len(missing))
    for u in g["units"]:
        transformed = (int(np.sign(v[u])), float(c[u]), *map(float, R[u] @ P))
        print(" unit", u, "generator successor",
              [j for j, k in enumerate(keys) if k == transformed])
    if len(missing) <= 2:
        for k in missing:
            print(" missing scaled row:", np.array(k[2:]))
    catalog.append(g)

print("\nSign capacities:",
      {s: int(np.sum(np.sign(v) == s)) for s in (-1, 1)})
import pickle
with open("/work/orbits.pkl", "wb") as f:
    pickle.dump({"catalog": catalog, "keys": keys}, f)
