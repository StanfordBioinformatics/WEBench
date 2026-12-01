# WHY: Recompute exact classification of layer 1 units and identify the unique A units.
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']; B_W1 = W['B_W1']; B_b1 = W['B_b1']

def exact_bounds(W_row, b_val):
    b = Fraction(b_val)
    abs_sum = Fraction(0)
    for w in W_row:
        abs_sum += abs(Fraction(w))
    return b - abs_sum, b + abs_sum

def is_proportional_vec(v1, b1, v2, b2):
    # v1, v2 arrays of Fractions, b1,b2 Fractions
    # returns s>0 if v2 = s*v1 and b2 = s*b1
    nz = [j for j in range(16) if v1[j] != 0]
    if not nz:
        if all(w == 0 for w in v2):
            if b1 == 0:
                if b2 == 0:
                    return Fraction(1)
                return None
            s = Fraction(b2, b1)
            if s > 0:
                return s
        return None
    idx = nz[0]
    s = Fraction(v2[idx], v1[idx])
    if s <= 0:
        return None
    for j in range(16):
        if Fraction(v2[j]) != s * v1[j]:
            return None
    if Fraction(b2) != s * b1:
        return None
    return s

A1_w = [[Fraction(w) for w in A_W1[i]] for i in range(256)]
A1_b = [Fraction(b) for b in A_b1]
B1_w = [[Fraction(w) for w in B_W1[i]] for i in range(256)]
B1_b = [Fraction(b) for b in B_b1]

# Classify A and B units
A_dead = []; A_active = []; A_mixed = []
for i in range(256):
    mn, mx = exact_bounds(A_W1[i], A_b1[i])
    if mx <= 0:
        A_dead.append(i)
    elif mn >= 0:
        A_active.append(i)
    else:
        A_mixed.append(i)

B_dead = []; B_active = []; B_mixed = []
for i in range(256):
    mn, mx = exact_bounds(B_W1[i], B_b1[i])
    if mx <= 0:
        B_dead.append(i)
    elif mn >= 0:
        B_active.append(i)
    else:
        B_mixed.append(i)

print("A dead:", len(A_dead), "active:", len(A_active), "mixed:", len(A_mixed))
print("B dead:", len(B_dead), "active:", len(B_active), "mixed:", len(B_mixed))

# Now find equivalence classes among mixed units (kind 2) across both networks.
# Build list of mixed units with network tag
mixed_units = [(i, 'A', A1_w[i], A1_b[i]) for i in A_mixed] + [(i, 'B', B1_w[i], B1_b[i]) for i in B_mixed]
n = len(mixed_units)
# adjacency for proportionality
adj = [[] for _ in range(n)]
for i in range(n):
    for j in range(i+1, n):
        wi, bi = mixed_units[i][2], mixed_units[i][3]
        wj, bj = mixed_units[j][2], mixed_units[j][3]
        if is_proportional_vec(wi, bi, wj, bj) is not None:
            adj[i].append(j)
            adj[j].append(i)

visited = [False]*n
components = []
for i in range(n):
    if not visited[i]:
        comp = []
        stack = [i]
        visited[i] = True
        while stack:
            v = stack.pop()
            comp.append(v)
            for nb in adj[v]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        components.append(comp)

# Count shared, A-only, B-only
shared = 0; onlyA = 0; onlyB = 0
onlyA_indices = []; onlyB_indices = []
for comp in components:
    nets = set(mixed_units[i][1] for i in comp)
    if nets == {'A'}:
        onlyA += 1
        for i in comp:
            onlyA_indices.append(mixed_units[i][0])
    elif nets == {'B'}:
        onlyB += 1
        for i in comp:
            onlyB_indices.append(mixed_units[i][0])
    else:
        shared += 1
print(f"Layer 1 kind 2 groups: total {len(components)}, shared {shared}, A-only {onlyA}, B-only {onlyB}")
print("A-only neuron indices:", sorted(onlyA_indices))
print("B-only neuron indices:", sorted(onlyB_indices))

# Check the exact bounds of these A-only mixed neurons
print("\nA-only mixed neurons bounds:")
for idx in sorted(onlyA_indices):
    mn, mx = exact_bounds(A_W1[idx], A_b1[idx])
    print(f"  A{idx}: min={float(mn)}, max={float(mx)}")
