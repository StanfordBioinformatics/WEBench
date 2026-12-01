# WHY: Read sparse weight equations and strongly connected components; this is structural weight analysis, not execution.
import numpy as np
import networkx as nx
A, b, v, h = (W[k] for k in ("W", "b", "V", "h0"))
g = nx.DiGraph()
g.add_nodes_from(range(25))
for i in range(25):
    js = np.flatnonzero(A[i])
    terms = " ".join(f"{A[i,j]:+g}*h{j}" for j in js)
    print(f"h{i}' = R({terms} {b[i]:+g}); initial={h[i]:g}")
    for j in js:
        g.add_edge(int(j), i)
print("SCCs in topological order:")
scc = list(nx.strongly_connected_components(g))
cg = nx.condensation(g, scc)
for u in nx.topological_sort(cg):
    print(sorted(cg.nodes[u]["members"]))
np.savez("/work/source_weights.npz", **W)
