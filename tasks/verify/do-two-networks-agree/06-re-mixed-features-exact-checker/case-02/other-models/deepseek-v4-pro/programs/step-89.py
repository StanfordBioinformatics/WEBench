# WHY: Compute maximum matching of proportional layer 1 units between A and B.
import numpy as np
from fractions import Fraction
import networkx as nx

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

def get_vec(row, bias):
    return [Fraction.from_float(float(bias))] + [Fraction.from_float(float(v)) for v in row]

A_vecs = [get_vec(A_W1[i], A_b1[i]) for i in range(256)]
B_vecs = [get_vec(B_W1[i], B_b1[i]) for i in range(256)]

def proportional(vA, vB):
    ratio = None
    for a, b in zip(vA, vB):
        if a == 0 and b == 0: continue
        if a == 0 or b == 0: return None
        r = b / a
        if ratio is None: ratio = r
        elif ratio != r: return None
    if ratio is not None and ratio > 0:
        return ratio
    if all(a==0 for a in vA) and all(b==0 for b in vB):
        return Fraction(1,1)
    return None

G = nx.Graph()
G.add_nodes_from([('A', i) for i in range(256)], bipartite=0)
G.add_nodes_from([('B', i) for i in range(256)], bipartite=1)
for i in range(256):
    for j in range(256):
        if proportional(A_vecs[i], B_vecs[j]) is not None:
            G.add_edge(('A', i), ('B', j))

matching = nx.bipartite.maximum_matching(G, top_nodes=[('A', i) for i in range(256)])
matched_A = [i for i in range(256) if ('A', i) in matching]
matched_B = [i for i in range(256) if ('B', i) in matching]
print("Matched A:", len(matched_A), "Matched B:", len(matched_B))
unmatched_A = [i for i in range(256) if ('A', i) not in matching]
unmatched_B = [i for i in range(256) if ('B', i) not in matching]
print("Unmatched A:", len(unmatched_A))
print("Unmatched B:", len(unmatched_B))
# Check if any unmatched unit is all-zero
for i in unmatched_A:
    if all(v==0 for v in A_vecs[i]):
        print(f" A{i} all zero")
for i in unmatched_B:
    if all(v==0 for v in B_vecs[i]):
        print(f" B{i} all zero")
