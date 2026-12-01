# WHY: Read source equations and graph structure directly from weights.
import numpy as np
import networkx as nx
np.savez('/work/source_weights.npz', **W)
A,U,b,V,c=[W[k] for k in ('W','U','b','V','c')]
for i in range(48):
    terms = [f'{A[i,j]:g}*h{j}' for j in np.flatnonzero(A[i])]
    terms += [f'{U[i,j]:g}*x{j}' for j in np.flatnonzero(U[i])]
    if b[i]: terms += [f'{b[i]:g}']
    print(f'h{i} = relu('+' + '.join(terms)+')', 'V:', V[:,i])
print('c',c)
G=nx.DiGraph()
G.add_nodes_from(range(48))
G.add_edges_from((j,i) for i,j in zip(*np.nonzero(A)))
print('SCCs',list(nx.strongly_connected_components(G)))
