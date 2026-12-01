# WHY: Compute weight-derived reachability decompositions for the two affine linear blocks and their joint system.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
D=np.load("/work/linear_parts.npz")
np.set_printoptions(precision=10,suppress=False,linewidth=200)
out={}
systems={}
for p in ("A","B"):
    systems[p]=(D[p+"_L"],np.column_stack((D[p+"_G"],D[p+"_b"])))
systems["joint"]=(block_diag(D["A_L"],D["B_L"]),
                  np.vstack((systems["A"][1],systems["B"][1])))
for p,(L,G) in systems.items():
    K=[G]
    for k in range(1,128):
        K.append(L@K[-1])
    K=np.concatenate(K,axis=1)
    U,s,_=np.linalg.svd(K,full_matrices=False)
    print("\n",p,"Krylov singular values",s)
    for q in ([16,20,22,24,27,30] if p!="joint" else [16,20,24,25,26,27,28,30,32,40]):
        if q>=len(L):continue
        Q=U[:,:q]
        print("q",q,"relative input residual",np.linalg.norm(G-Q@(Q.T@G))/np.linalg.norm(G),
              "invariance residual",np.linalg.norm(L@Q-Q@(Q.T@L@Q)))
    out[p+"_U"]=U
    out[p+"_s"]=s
    out[p+"_L"]=L
    out[p+"_G"]=G
np.savez("/work/reachability.npz",**out)
