# WHY: Analyze only the weight graph and exact coefficients; no network is executed.
import numpy as np
import networkx as nx
from fractions import Fraction
A, b, V = W["W"], W["b"], W["V"]
for i in range(len(b)):
    terms = [f"({Fraction(float(A[i,j]))})h{j}" for j in np.flatnonzero(A[i])]
    print(f"h{i}' = relu(" + " + ".join(terms) + f" + ({Fraction(float(b[i]))}))")
g = nx.DiGraph()
g.add_nodes_from(range(len(b)))
g.add_edges_from((int(j), i) for i in range(len(b)) for j in np.flatnonzero(A[i]))
print("SCCs:", list(nx.strongly_connected_components(g)))
print("Output support:", [np.flatnonzero(row).tolist() for row in V])
np.savez("/work/source_copy.npz", **{k: W[k] for k in ("W","b","V","c","h0")})
