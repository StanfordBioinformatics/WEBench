# WHY: Compute exact weight orbits and their occupancy; no network outputs or activations are evaluated.
import numpy as np
from sympy.combinatorics import Permutation, PermutationGroup
from collections import defaultdict

d = np.load("/work/source_weights.npz")
A, b, a = d["W1"], d["b1"], d["W2"][0]
perms = [np.argmax(g, axis=0) for g in d["gens"]]
G = PermutationGroup([Permutation(p.tolist()) for p in perms])
print("Group order:", G.order())
print("Generator indexing:", [p.tolist() for p in perms])

R, C = np.abs(a)[:, None] * A, np.abs(a) * b
def orbit(row):
    seen = {tuple(row)}
    todo = [tuple(row)]
    while todo:
        t = todo.pop()
        for p in perms:
            q = tuple(t[i] for i in p)
            if q not in seen:
                seen.add(q)
                todo.append(q)
    return seen

classes = {}
for u in range(len(b)):
    orb = orbit(R[u])
    key = (int(np.sign(a[u])), float(C[u]), min(orb))
    if key not in classes:
        classes[key] = {"orbit": orb, "units": []}
    classes[key]["units"].append(u)

np.set_printoptions(linewidth=200)
for j, (key, v) in enumerate(classes.items()):
    seen = {tuple(R[u]) for u in v["units"]}
    print("\nClass", j, "sign", key[0], "bias", key[1],
          "orbit_size", len(v["orbit"]), "units", v["units"],
          "unique_present", len(seen), "missing", len(v["orbit"] - seen))
    print("canonical row:", np.array(key[2]))
    if len(v["orbit"]) <= 6:
        for t in sorted(v["orbit"]):
            us = [u for u in v["units"] if tuple(R[u]) == t]
            print(" row", np.array(t), "units", us)
print("\nScale-free bias by unit:", list(enumerate(C)))
