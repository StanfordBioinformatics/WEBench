# WHY: Enumerate permutation orbits of weights only; incomplete orbits reveal forced repairs.
import numpy as np
from collections import defaultdict
D = np.load("/work/source_weights.npz")
A, b, v = D["W1"], D["b1"], D["W2"][0]
G = D["gens"][0]
I = np.eye(A.shape[1], dtype=np.float64)
powers = [I]
P = G.copy()
while not np.array_equal(P, I):
    powers.append(P.copy())
    P = P @ G
    assert len(powers) <= 10000
print("Group order:", len(powers))
p = np.argmax(G, axis=1)
seen = set()
cycles = []
for i in range(len(p)):
    if i not in seen:
        cycle = []
        j = i
        while j not in seen:
            seen.add(j)
            cycle.append(int(j))
            j = int(p[j])
        cycles.append(cycle)
print("Permutation cycles:", cycles)
R = np.abs(v)[:, None] * A
C = np.abs(v) * b
groups = defaultdict(list)
states_by_key = {}
for u in range(len(v)):
    states = sorted({tuple(R[u] @ P) for P in powers})
    key = (int(np.sign(v[u])), float(C[u]), states[0])
    groups[key].append(u)
    states_by_key[key] = states
np.set_printoptions(linewidth=220, precision=10, suppress=True)
for k, (key, units) in enumerate(sorted(groups.items(), key=lambda item: min(item[1]))):
    states = states_by_key[key]
    present = {tuple(R[u]) for u in units}
    missing = [r for r in states if r not in present]
    print(f"Orbit {k}: sign={key[0]:+d}, bias={key[1]}, size={len(states)}, units={units}, missing={len(missing)}, duplicates={len(units)-len(present)}")
    if len(missing) <= 4:
        for r in missing:
            print("  Missing scale-free row:", np.array(r))
