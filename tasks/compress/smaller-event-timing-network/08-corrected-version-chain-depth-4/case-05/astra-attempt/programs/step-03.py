# WHY: Algebraically normalize the output-relevant subsystem; no recurrence is evaluated.
import numpy as np
import networkx as nx
S = np.load("/work/source_weights.npz")
A, b, V, h = S["W"], S["b"], S["V"], S["h0"]
G = nx.DiGraph()
G.add_nodes_from(range(25))
G.add_edges_from((int(j), int(i)) for i,j in zip(*np.nonzero(A)))
relevant = set(np.flatnonzero(np.any(V != 0, axis=0)))
for k in list(relevant):
    relevant |= nx.ancestors(G, k)

names = ["a","pa","b","pb","z","u","pu","v","pv","d","w","pw","q","pq"]
idx = np.array([8,5,19,6,10,9,13,18,7,0,1,22,3,2])
sc = np.array([1/32,8,1,1,1/8,1/2,1/16,32,1/2,1/8,32,1/2,1,1/2])
assert relevant == set(idx)
An = sc[:,None] * A[np.ix_(idx,idx)] / sc[None,:]
bn = sc * b[idx]
hn = sc * h[idx]
Vn = V[:,idx] / sc[None,:]
print("Output-relevant units:", sorted(relevant))
for i,n in enumerate(names):
    terms = [(names[j], An[i,j]) for j in np.flatnonzero(An[i])]
    print(n, "incoming:", terms, "bias:", bn[i], "initial coordinate:", hn[i])
print("Readout:")
for j in range(4):
    print(j, [(names[k],Vn[j,k]) for k in np.flatnonzero(Vn[j])], "bias:", S["c"][j])
np.savez("/work/normalized_weights.npz", W=An,b=bn,V=Vn,c=S["c"],h0=hn,
         names=np.array(names),indices=idx,scales=sc)
