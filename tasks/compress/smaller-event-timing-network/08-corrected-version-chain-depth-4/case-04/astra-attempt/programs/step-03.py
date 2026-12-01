# WHY: Apply an exact diagonal change of coordinates to the weights, and inspect
# the output-relevant dependency graph. No recurrence or network evaluation is performed.
import numpy as np
import networkx as nx

A, b, V, h0 = (np.asarray(W[k]) for k in ("W", "b", "V", "h0"))
G = nx.DiGraph()
G.add_nodes_from(range(26))
for i, j in zip(*np.nonzero(A)):
    G.add_edge(int(j), int(i))
relevant = set(np.flatnonzero(np.any(V != 0, axis=0)))
for i in list(relevant):
    relevant.update(nx.ancestors(G, int(i)))
print("Relevant units:", sorted(relevant))
print("Irrelevant units:", sorted(set(range(26)) - relevant))

coords = [
    (1, .5, "a"), (13, 1., "pa"), (12, 8., "za"),
    (24, 8., "bclk"), (3, .5, "pb"), (14, 32., "zb"),
    (7, 1/32, "e"),
    (9, .5, "q1"), (6, 1., "p1"), (19, 8., "d1"),
    (18, 32., "q2"), (5, 8., "p2"), (25, 32., "d2"),
    (2, 4., "q3"), (22, 1/8, "p3"), (16, 4., "d3"),
    (15, .5, "q4"), (23, 16., "p4")
]
idx = np.array([x[0] for x in coords])
sc = np.array([x[1] for x in coords])
names = [x[2] for x in coords]
assert set(idx) == relevant
An = sc[:,None] * A[np.ix_(idx,idx)] / sc[None,:]
bn = sc * b[idx]
Vn = V[:,idx] / sc[None,:]
hn = sc * h0[idx]
for i, name in enumerate(names):
    terms = [f"{An[i,j]:g}*{names[j]}" for j in np.flatnonzero(An[i])]
    print(f"{name}' = ReLU(" + " + ".join(terms + [f"{bn[i]:g}"]) + f"); initial={hn[i]:g}")
print("Normalized readout:", Vn)
print("Output bias:", W["c"])
np.savez("/work/normalized.npz", W=An, b=bn, V=Vn, c=W["c"], h0=hn,
         names=np.array(names))
np.save("/work/source_initial.npy", h0[None,:])
