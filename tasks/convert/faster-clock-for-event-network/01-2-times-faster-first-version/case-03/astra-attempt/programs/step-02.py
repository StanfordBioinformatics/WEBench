# WHY: Analyze the weight graph and exact sparse equations, without evaluating any state.
import numpy as np
import networkx as nx
from fractions import Fraction
A = W["W"]
g = nx.DiGraph()
g.add_nodes_from(range(21))
for i in range(21):
    parts = []
    for j in np.flatnonzero(A[i]):
        g.add_edge(int(j), i)
        parts.append(f"({Fraction(float(A[i,j]))})h{j}")
    print(f"h{i}' = relu(" + " + ".join(parts) + f" + ({Fraction(float(W['b'][i]))}))")
print("SCCs:", sorted([sorted(s) for s in nx.strongly_connected_components(g)], key=lambda s:s[0]))
print("Initial values:", [(i, str(Fraction(float(v)))) for i,v in enumerate(W["h0"]) if v])
np.savez("/work/source_arrays.npz", **{k:np.array(v) for k,v in W.items()})
