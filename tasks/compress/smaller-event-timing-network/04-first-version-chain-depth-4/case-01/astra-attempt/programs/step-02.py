# WHY: Algebraically normalize the weight tensors and trace output dependencies; no recurrent states are computed.
import numpy as np
import networkx as nx
s = np.array([16,1,32,1/8,1/16,1,1/2,1/4,1/16,1,16,1/4,
              1/4,1/4,1/8,1,1/16,2,1/4,32,1/2,8,1/8,16,8,1/2],
             dtype=np.float64)
A = W["W"] * s[None,:] / s[:,None]
d = W["b"] / s
C = W["V"] * s[None,:]
z0 = W["h0"] / s
G = nx.DiGraph()
G.add_nodes_from(range(26))
G.add_edges_from((int(j), int(i)) for i,j in zip(*np.nonzero(A)))
used = set(np.flatnonzero(np.any(C != 0, axis=0)))
for i in list(used):
    used |= nx.ancestors(G, i)
print("Output-relevant units:", sorted(used))
for i in range(26):
    terms = [(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])]
    print(i, "incoming", terms, "bias",d[i],"normalized initial parameter",z0[i],
          "" if i in used else "UNUSED")
print("Normalized output weights:\n", C)
print("Output biases:", W["c"])
np.savez("/work/normalized.npz", W=A,b=d,V=C,c=W["c"],h0=z0,scales=s)
np.savez("/work/source_copy.npz", **{k:np.array(v) for k,v in W.items()})
