# WHY: Read sparse weight equations and dependencies; no state transitions are evaluated.
import numpy as np
import networkx as nx
A, b, V, c, h = (np.asarray(W[k]) for k in ("W", "b", "V", "c", "h0"))
for i in range(len(b)):
    terms = " + ".join(f"({A[i,j]:g})*h{j}" for j in np.flatnonzero(A[i]))
    print(f"h{i}' = relu({terms} + ({b[i]:g})); h0={h[i]:g}")
for i in range(len(c)):
    print("output", i, [(int(j), float(V[i,j])) for j in np.flatnonzero(V[i])], "bias", c[i])
g = nx.DiGraph()
g.add_nodes_from(range(len(b)))
g.add_edges_from((int(j), int(i)) for i, j in zip(*np.nonzero(A)))
print("Strongly connected components:", list(nx.strongly_connected_components(g)))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
