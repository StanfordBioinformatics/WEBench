# WHY: Repair only the six forced-damaged units by completing surviving signed orbits,
# then verify the structural guarantees exactly, without running the network.
import numpy as np
from collections import defaultdict, Counter

analysis = np.load("/work/orbit_analysis.npz")
group = analysis["group"]
r = analysis["r"]
c = analysis["c"]
signs = analysis["signs"]
a = np.abs(W["W2"][0])
budget = int(W["num_damaged"][0])

def orbit(row):
    return sorted({tuple(row[p]) for p in group})

classes = defaultdict(list)
orbits = {}
for u in range(34):
    rows = orbit(r[u])
    key = (int(signs[u]), float(c[u]), rows[0])
    classes[key].append(u)
    orbits[key] = rows

damaged = []
for key, units in classes.items():
    present = {tuple(r[u]) for u in units}
    if len(orbits[key]) - len(present) > budget:
        damaged.extend(units)
damaged.sort()
assert damaged == [0, 5, 6, 22, 23, 30]
assert len(damaged) == budget

missing = defaultdict(list)
for key, units in classes.items():
    healthy = [u for u in units if u not in damaged]
    if not healthy:
        continue
    present = {tuple(r[u]) for u in healthy}
    for row in orbits[key]:
        if row not in present:
            missing[key[0]].append((row, key[1], healthy[0]))

new_W1 = W["W1"].copy()
new_b1 = W["b1"].copy()
for sign in [-1, 1]:
    destinations = [u for u in damaged if signs[u] == sign]
    assert len(destinations) == len(missing[sign])
    for u, (row, bias, representative) in zip(destinations, missing[sign]):
        new_W1[u] = np.array(row, dtype=np.float64) / a[u]
        new_b1[u] = bias / a[u]
        print(f"Unit {u}: missing orbit member from representative {representative}, "
              f"sign {sign}, scale-free bias {bias}")

changed = np.flatnonzero(
    np.any(new_W1 != W["W1"], axis=1) | (new_b1 != W["b1"])
).tolist()
assert changed == damaged
healthy = [u for u in range(34) if u not in damaged]
assert np.array_equal(new_W1[healthy], W["W1"][healthy])
assert np.array_equal(new_b1[healthy], W["b1"][healthy])

rr = a[:, None] * new_W1
cc = a * new_b1
assert np.all(np.any(new_W1 != 0, axis=1))
assert len({(tuple(rr[u]), float(cc[u])) for u in range(34)}) == 34
signed_units = {
    (int(signs[u]), tuple(rr[u]), float(cc[u])) for u in range(34)
}
for u in range(34):
    for p in group:
        assert (int(signs[u]), tuple(rr[u, p]), float(cc[u])) in signed_units

assert new_W1.dtype == new_b1.dtype == np.float64
assert np.all(np.isfinite(new_W1)) and np.all(np.isfinite(new_b1))
assert max(np.abs(new_W1).max(), np.abs(new_b1).max()) <= 1e6
np.savez("/work/answer.npz", W1=new_W1, b1=new_b1)
print("Changed units:", changed)
print("Exact structural checks passed: nonzero rows, distinct scale-free units, complete signed orbits.")
print("All other units remain identical. Saved /work/answer.npz")
