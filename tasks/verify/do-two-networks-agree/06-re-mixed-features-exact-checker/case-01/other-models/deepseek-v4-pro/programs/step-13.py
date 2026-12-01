# WHY: Recompute exact bounds for layer 1 preactivations using rational arithmetic to avoid floating point misclassification.
import numpy as np
from fractions import Fraction

def exact_bounds(W_row, b_val):
    # W_row: array of 16 floats, b_val: float
    # returns min, max as Fractions
    b = Fraction(b_val)
    abs_sum = Fraction(0)
    for w in W_row:
        abs_sum += abs(Fraction(w))
    return b - abs_sum, b + abs_sum

A_W1 = W['A_W1']
A_b1 = W['A_b1']
B_W1 = W['B_W1']
B_b1 = W['B_b1']

def classify_units(W, b):
    kinds = []
    for i in range(256):
        mn, mx = exact_bounds(W[i], b[i])
        if mx <= 0:
            kinds.append(0)
        elif mn >= 0:
            kinds.append(1)
        else:
            kinds.append(2)
    return kinds

A_kinds = classify_units(A_W1, A_b1)
B_kinds = classify_units(B_W1, B_b1)
print("A layer 1 exact kinds: 0:", sum(1 for k in A_kinds if k==0),
      "1:", sum(1 for k in A_kinds if k==1),
      "2:", sum(1 for k in A_kinds if k==2))
print("B layer 1 exact kinds: 0:", sum(1 for k in B_kinds if k==0),
      "1:", sum(1 for k in B_kinds if k==1),
      "2:", sum(1 for k in B_kinds if k==2))

# Compare with previous: should be same.
# Now, for kind 2 units, let's find exact proportional matches using Fractions.
def proportional(z1_w, z1_b, z2_w, z2_b):
    # z1 = w1·x + b1, z2 = w2·x + b2.
    # Check if there exists s>0 such that w2 = s w1 and b2 = s b1.
    # We can find s by taking the first non-zero element of w1.
    nz = [j for j in range(16) if z1_w[j] != 0]
    if not nz:
        # w1 is all zero. Then w2 must be all zero, and b2 = s b1.
        if any(w != 0 for w in z2_w):
            return None
        if z1_b == 0:
            if z2_b == 0:
                return Fraction(1)  # any s, choose 1
            else:
                return None
        s = Fraction(z2_b, z1_b)
        if s <= 0:
            return None
        # also check that s * 0 = 0 ok.
        return s
    # Use first non-zero
    idx = nz[0]
    s = Fraction(z2_w[idx], z1_w[idx])
    if s <= 0:
        return None
    # Check all
    for j in range(16):
        if Fraction(z2_w[j]) != s * Fraction(z1_w[j]):
            return None
    if Fraction(z2_b) != s * Fraction(z1_b):
        return None
    return s

# Convert weights to list of Fractions for exact comparison
A1_w = [[Fraction(w) for w in A_W1[i]] for i in range(256)]
A1_b = [Fraction(b) for b in A_b1]
B1_w = [[Fraction(w) for w in B_W1[i]] for i in range(256)]
B1_b = [Fraction(b) for b in B_b1]

edges = []
for i in range(256):
    if A_kinds[i] != 2: continue
    for j in range(256):
        if B_kinds[j] != 2: continue
        s = proportional(A1_w[i], A1_b[i], B1_w[j], B1_b[j])
        if s is not None:
            edges.append((i, j, s))

print("Number of edges between kind 2 units:", len(edges))

# Find maximum matching
import networkx as nx
G = nx.Graph()
G.add_nodes_from(['A%d'%i for i in range(256) if A_kinds[i]==2], bipartite=0)
G.add_nodes_from(['B%d'%j for j in range(256) if B_kinds[j]==2], bipartite=1)
for i,j,s in edges:
    G.add_edge('A%d'%i, 'B%d'%j)
matching = nx.bipartite.maximum_matching(G, top_nodes=['A%d'%i for i in range(256) if A_kinds[i]==2])
matched_A = sum(1 for k in matching if k.startswith('A'))
matched_B = sum(1 for k in matching if k.startswith('B'))
print("Max matching size:", matched_A, "out of", sum(1 for k in A_kinds if k==2), "A kind 2, and", matched_B, "out of", sum(1 for k in B_kinds if k==2), "B kind 2")
