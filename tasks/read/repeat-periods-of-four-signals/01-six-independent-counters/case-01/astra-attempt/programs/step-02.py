# WHY: Read exact sparse coefficients and recurrent components; no state updates are computed.
import numpy as np
import sympy as sp
import networkx as nx
A, b, V, c, h0 = (W[k] for k in ("W", "b", "V", "c", "h0"))
q = lambda x: str(sp.Rational(float(x)))
G = nx.DiGraph()
G.add_nodes_from(range(23))
for i in range(23):
    terms = [(int(j), q(A[i,j])) for j in np.flatnonzero(A[i])]
    for j, _ in terms:
        G.add_edge(j, i)
    print(f"unit {i:2d}: incoming={terms}; bias={q(b[i])}; initial={q(h0[i])}")
print("SCCs:", sorted([sorted(s) for s in nx.strongly_connected_components(G)], key=lambda x:x[0]))
for j in range(4):
    print("output", j, [(int(i), q(V[j,i])) for i in np.flatnonzero(V[j])], "bias", q(c[j]))
