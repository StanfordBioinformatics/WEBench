# WHY: Extract the relevant scalar equations by a diagonal change of coordinates;
# this analyzes weights only and does not evaluate any recurrent states.
import numpy as np
import networkx as nx

d = np.load("/work/source_arrays.npz")
A, b, V, h = d["W"], d["b"], d["V"], d["h0"]
g = nx.DiGraph()
g.add_nodes_from(range(17))
g.add_edges_from((j, i) for i, j in zip(*np.nonzero(A)))
used = set(np.nonzero(np.any(V != 0, axis=0))[0])
relevant = set(used)
for i in used:
    relevant.update(nx.ancestors(g, i))
print("Output-relevant source units:", sorted(relevant))
print("Discardable units:", sorted(set(range(17)) - relevant))

# Each named coordinate equals scale * the indicated source coordinate.
coords = [
    ("a", 5, 1/32), ("pa", 6, 1/16), ("qa", 13, 4),
    ("b", 14, 16), ("pb", 2, 1/32), ("qb", 9, 1),
    ("u", 16, 1/4),
    ("d", 8, 1/16), ("pd", 7, 8),
    ("e", 1, 4), ("pe", 12, 2),
    ("f", 0, 2), ("pf", 10, 1/4)
]
idx = np.array([i for _, i, _ in coords])
sc = np.array([s for _, _, s in coords])
An = sc[:, None] * A[np.ix_(idx, idx)] / sc[None, :]
bn = sc * b[idx]
hn = sc * h[idx]
Vn = V[:, idx] / sc[None, :]
for r, (name, _, _) in enumerate(coords):
    terms = [(coords[j][0], float(An[r,j])) for j in range(len(coords)) if An[r,j] != 0]
    print(name, "incoming:", terms, "bias:", bn[r], "initial coordinate:", hn[r])
print("Normalized output matrix:\n", Vn)
np.savez("/work/normalized_weights.npz", W=An, b=bn, V=Vn, c=d["c"], h0=hn)
