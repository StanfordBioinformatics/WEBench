# WHY: Expose the source's algebraic mechanism by positive diagonal
# coordinate scaling and dependency analysis, without evaluating a trajectory.
import numpy as np
import networkx as nx

S = W
names = [
    "p11", "d8", "pA", "p8", "d10", "d7", "x11", "xB", "xA", "p10",
    "d11", "x7", "junk", "dB", "p7", "x10", "z", "u", "pB", "x8"
]
scale = np.array([
    1, 8, 1, 8, 2, .25, .125, 4, .125, 32,
    .25, .5, 1, 1/16, 1/32, 1/16, .25, 32, 16, 1
], dtype=np.float64)
A = scale[:, None] * S["W"] / scale[None, :]
b = scale * S["b"]
V = S["V"] / scale[None, :]
initial = scale * S["h0"]

g = nx.DiGraph()
g.add_nodes_from(range(20))
for i, j in zip(*np.nonzero(A)):
    g.add_edge(int(j), int(i))
relevant = set(np.nonzero(np.any(V != 0, axis=0))[0])
for i in list(relevant):
    relevant.update(nx.ancestors(g, i))

for i in sorted(relevant):
    terms = [(names[j], float(A[i, j])) for j in np.flatnonzero(A[i])]
    print(names[i], "incoming:", terms, "bias:", b[i],
          "initial coordinate:", initial[i])
for j in range(4):
    print("output", j, [(names[i], float(V[j, i])) for i in np.flatnonzero(V[j])],
          "bias:", S["c"][j])

np.savez("/work/normalized_source.npz", W=A, b=b, V=V,
         c=S["c"], h0=initial)
