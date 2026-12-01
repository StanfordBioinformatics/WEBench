# WHY: Audit source connectivity directly from weights to correct any transcription
# error in the analytic mechanism, without using behavior to select new weights.
import numpy as np
import networkx as nx
A = W["W"]
for i in range(len(A)):
    terms = [(int(j), float(A[i,j])) for j in np.flatnonzero(A[i])]
    print(f"h[{i}] <- {terms}; bias={W['b'][i]}; initial={W['h0'][i]}")
G = nx.DiGraph()
G.add_nodes_from(range(len(A)))
for i, j in zip(*np.nonzero(A)):
    G.add_edge(int(j), int(i))
observed = set(np.flatnonzero(np.any(W["V"] != 0, axis=0)))
relevant = set(observed)
for i in observed:
    relevant.update(nx.ancestors(G, i))
print("Directly observed units:", sorted(observed))
print("Output-relevant units:", sorted(relevant))
print("Strongly connected components:",
      sorted([sorted(s) for s in nx.strongly_connected_components(G)]))
