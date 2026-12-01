# WHY: Read sparse connectivity and graph structure from weights only, and save a local source copy for algebraic analysis.
import numpy as np
import networkx as nx
np.savez('/work/source_copy.npz', **{k: np.asarray(W[k]) for k in ['W','b','V','c','h0']})
A, b = W['W'], W['b']
for i in range(24):
    terms = " ".join(f"{A[i,j]:+g}*h{j}" for j in np.flatnonzero(A[i]))
    print(f"h{i}' = relu({terms} {b[i]:+g}); initial={W['h0'][i]:g}")
g = nx.DiGraph()
g.add_nodes_from(range(24))
g.add_edges_from((j,i) for i,j in zip(*np.nonzero(A)))
print("SCCs:", list(nx.strongly_connected_components(g)))
print("Output support:", [np.flatnonzero(row).tolist() for row in W['V']])
