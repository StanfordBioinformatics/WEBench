# WHY: Examine sparsity and weight signatures, without evaluating any network on inputs.
import numpy as np
import networkx as nx
S = np.load("/work/sources.npz")
np.set_printoptions(precision=5, suppress=True, linewidth=200)
for p in ["A","B"]:
    I=S[p+"_W_ih"].reshape(3,64,8)
    R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64)
    bh=S[p+"_b_hh"].reshape(3,64)
    V=S[p+"_V"]
    print("\nSOURCE",p)
    print("unit: nonzero input counts; recurrent row counts; input norms; recurrent norms; biases; V norm")
    for j in range(64):
        print(j, np.count_nonzero(I[:,j],axis=1),np.count_nonzero(R[:,j],axis=1),
              np.round(np.linalg.norm(I[:,j],axis=1),3),
              np.round(np.linalg.norm(R[:,j],axis=1),3),
              np.round(bi[:,j],4),np.round(bh[:,j],4),round(np.linalg.norm(V[:,j]),3))
    G=nx.DiGraph()
    G.add_nodes_from(range(64))
    for i,j in zip(*np.where(np.any(R != 0, axis=0))): G.add_edge(int(j),int(i))
    print("Strong components:",list(nx.strongly_connected_components(G)))
    masks={}
    for j in range(64):
        key=(I[:,j]!=0).tobytes()+(R[:,j]!=0).tobytes()
        masks.setdefault(key,[]).append(j)
    print("Identical sparsity groups:",list(masks.values()))
