# WHY: check if there is a perfect bipartite matching between A and B layer 1 units based on exact proportionality
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

A1_rows = [[Fraction.from_float(v) for v in A_W1[i]] for i in range(256)]
A1_bias = [Fraction.from_float(A_b1[i]) for i in range(256)]
B1_rows = [[Fraction.from_float(v) for v in B_W1[i]] for i in range(256)]
B1_bias = [Fraction.from_float(B_b1[i]) for i in range(256)]

# Build adjacency: B can be matched to A if exists s>0 such that B = s * A
adj = np.zeros((256, 256), dtype=bool)
for iB in range(256):
    rowB = B1_rows[iB]; biasB = B1_bias[iB]
    for iA in range(256):
        rowA = A1_rows[iA]; biasA = A1_bias[iA]
        s = None
        ok = True
        for j in range(16):
            a = rowA[j]; b = rowB[j]
            if a==0 and b==0: continue
            if a==0 or b==0: ok=False; break
            cand = b / a
            if s is None: s = cand
            elif s != cand: ok=False; break
        if not ok: continue
        if s is None:
            # both zero rows
            if biasA == 0 and biasB == 0:
                s = Fraction(1,1)
            elif biasA != 0 and biasB != 0:
                s = biasB / biasA
                if s <= 0: ok=False
            else: ok=False
        if ok and s is not None and s > 0:
            if biasB == s * biasA:
                adj[iB, iA] = True
print("Edges:", adj.sum())
# Use maximum matching (Hungarian? We'll use simple DFS based on networkx)
import networkx as nx
G = nx.Graph()
G.add_nodes_from([('B', i) for i in range(256)], bipartite=0)
G.add_nodes_from([('A', i) for i in range(256)], bipartite=1)
for iB in range(256):
    for iA in range(256):
        if adj[iB, iA]:
            G.add_edge(('B', iB), ('A', iA))
# Find maximum matching
matching = nx.bipartite.maximum_matching(G, top_nodes=[('B', i) for i in range(256)])
# Count matched B nodes
matched_B = sum(1 for n in matching if isinstance(n, tuple) and n[0]=='B')
print("Matched B in max matching:", matched_B)
unmatched_B = [i for i in range(256) if ('B', i) not in matching]
print("Unmatched B:", len(unmatched_B))
print("Unmatched B indices:", unmatched_B[:20])
