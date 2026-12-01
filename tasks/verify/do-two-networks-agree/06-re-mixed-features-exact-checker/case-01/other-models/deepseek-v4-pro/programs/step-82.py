# WHY: Identify exact matches between A and B layer 1 neurons and list unmatched.
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

def exact_match(v1, b1, v2, b2):
    # returns s if v2 = s*v1 and b2 = s*b1, else None
    nz = np.where(np.abs(v1) > 1e-12)[0]
    if len(nz) == 0:
        if np.all(np.abs(v2) < 1e-12):
            if abs(b1) > 1e-12:
                s = b2 / b1
                if s > 0: return s
            elif abs(b2) < 1e-12:
                return 1.0
        return None
    idx = nz[0]
    s = v2[idx] / v1[idx]
    if s <= 0: return None
    if not np.allclose(v2, s * v1): return None
    if not np.allclose(b2, s * b1): return None
    return s

# Build bipartite graph and max matching
import networkx as nx
G = nx.Graph()
G.add_nodes_from(['A%d'%i for i in range(256)], bipartite=0)
G.add_nodes_from(['B%d'%i for i in range(256)], bipartite=1)
for i in range(256):
    for j in range(256):
        s = exact_match(A_W1[i], A_b1[i], B_W1[j], B_b1[j])
        if s is not None:
            G.add_edge('A%d'%i, 'B%d'%j)

matching = nx.bipartite.maximum_matching(G, top_nodes=['A%d'%i for i in range(256)])
matched_A = [int(k[1:]) for k in matching if k.startswith('A')]
matched_B = [int(matching['A%d'%i][1:]) for i in range(256) if 'A%d'%i in matching]

print("Number of matched A:", len(matched_A))
unmatched_A = sorted(set(range(256)) - set(matched_A))
print("Unmatched A indices:", unmatched_A)

# Classify unmatched A
def classify(W_row, b_val):
    b = Fraction(b_val)
    abs_sum = Fraction(0)
    for w in W_row:
        abs_sum += abs(Fraction(w))
    mn = b - abs_sum
    mx = b + abs_sum
    if mx <= 0: return 0
    if mn >= 0: return 1
    return 2

for i in unmatched_A:
    k = classify(A_W1[i], A_b1[i])
    print(f"  A{i}: kind={k} (max={float(Fraction(A_b1[i]) + sum(abs(Fraction(w)) for w in A_W1[i]))})")
