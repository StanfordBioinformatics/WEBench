# WHY: Identify structural components and potentially redundant states from source weights.
import numpy as np
import networkx as nx
w = np.load("/work/sources.npz")
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for p in ["A", "B"]:
    I = w[p+"_W_ih"].reshape(3,64,8)
    R = w[p+"_W_hh"].reshape(3,64,64)
    bi = w[p+"_b_ih"].reshape(3,64)
    bh = w[p+"_b_hh"].reshape(3,64)
    V = w[p+"_V"]
    print("\n",p)
    print("unit | input norms r,z,n | rec nnz r,z,n | rec norms r,z,n | bias r,z,ni,nh | V norm")
    for j in range(64):
        print(j, np.round(np.linalg.norm(I[:,j],axis=1),4),
              np.count_nonzero(R[:,j],axis=1),np.round(np.linalg.norm(R[:,j],axis=1),3),
              np.round([bi[0,j]+bh[0,j],bi[1,j]+bh[1,j],bi[2,j],bh[2,j]],5),
              round(np.linalg.norm(V[:,j]),3))
    adj = np.any(R != 0, axis=0)
    G = nx.from_numpy_array(adj.T, create_using=nx.DiGraph)
    print("SCC:", sorted([sorted(x) for x in nx.strongly_connected_components(G)],key=lambda x:(-len(x),x)))
    print("Input-zero units all gates:",np.where(~np.any(I != 0,axis=(0,2)))[0])
    print("Recurrent-zero rows:",[np.where(~np.any(R[k] != 0,axis=1))[0].tolist() for k in range(3)])
