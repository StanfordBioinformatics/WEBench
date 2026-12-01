# WHY: Compute the set of units that influence the output (backward from V) and are influenced by input (forward from U)
import numpy as np

data = np.load('/work/_public.npz')
W = data['W']
U = data['U']
V = data['V']

n = 48
# Backward: start from units that have non-zero V columns
V_units = set(np.where(np.any(V != 0, axis=0))[0])
print("Units with non-zero V columns:", sorted(V_units))

# Do BFS backward through W to find all units that influence V_units
influential = set(V_units)
queue = list(V_units)
while queue:
    u = queue.pop(0)
    # find predecessors: units j such that W[u, j] != 0
    preds = set(np.where(W[u] != 0)[0])
    new = preds - influential
    if new:
        influential.update(new)
        queue.extend(new)
print("All units influencing output:", sorted(influential))
print("Count:", len(influential))

# Forward: start from units that have non-zero U rows
U_units = set(np.where(np.any(U != 0, axis=1))[0])
print("Units with non-zero U rows:", sorted(U_units))
# BFS forward through W to find all units influenced by input
reachable = set(U_units)
queue = list(U_units)
while queue:
    u = queue.pop(0)
    # find successors: units j such that W[j, u] != 0
    succs = set(np.where(W[:, u] != 0)[0])
    new = succs - reachable
    if new:
        reachable.update(new)
        queue.extend(new)
print("All units reachable from input:", sorted(reachable))
print("Count:", len(reachable))

# Intersection: units that are both influenced by input and influence output
active = influential.intersection(reachable)
print("Active units (in both):", sorted(active))
print("Count:", len(active))

# Units that are in influential but not reachable: they are constant or depend only on initial state? 
const_in = influential - reachable
print("Influential but not reachable:", sorted(const_in))
# Units in reachable but not influential: they don't affect output
unused = reachable - influential
print("Reachable but not influential:", sorted(unused))
