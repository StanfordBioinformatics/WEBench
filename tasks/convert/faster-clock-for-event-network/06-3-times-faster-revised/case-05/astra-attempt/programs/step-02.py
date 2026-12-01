# WHY: Analyze weight dependencies and exact coefficients, without evaluating any network state.
import numpy as np
import networkx as nx
from fractions import Fraction
A, b, V = W["W"], W["b"], W["V"]
g = nx.DiGraph()
g.add_nodes_from(range(A.shape[0]))
g.add_edges_from((int(j), int(i)) for i, j in zip(*np.nonzero(A)))
readout = set(map(int, np.nonzero(V)[1]))
live = set(readout)
for i in readout:
    live |= nx.ancestors(g, i)
print("Readout units:", sorted(readout))
print("Output-relevant units:", sorted(live))
print("Recurrent components:", [sorted(s) for s in nx.strongly_connected_components(g) if len(s)>1])
for i in sorted(live):
    terms = [(int(j), str(Fraction(float(A[i,j])))) for j in np.flatnonzero(A[i])]
    print(f"h[{i}]': weights={terms}, bias={Fraction(float(b[i]))}, initial={Fraction(float(W['h0'][i]))}")
np.savez("/work/source_weights.npz", **{k: np.array(v) for k,v in W.items()})
