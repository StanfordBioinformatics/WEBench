# WHY: Use matrix Krylov products and Gramians, not input trajectories, to find shared reachable directions.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
D=np.load("/work/sources.npz"); S=np.load("/work/structure.npz")
M=block_diag(S["A_M"],S["B_M"])
G=np.column_stack([np.vstack([S["A_U"],S["B_U"]]),np.r_[S["A_b"],S["B_b"]]])
data={"M":M,"G":G}
for p,m,g in [("A",S["A_M"],np.c_[S["A_U"],S["A_b"]]),
              ("B",S["B_M"],np.c_[S["B_U"],S["B_b"]]),("joint",M,G)]:
    terms=[]; q=g.copy()
    for i in range(100):
        terms.append(q); q=m@q
    K=np.concatenate(terms,axis=1)
    u,s,v=np.linalg.svd(K,full_matrices=False)
    print("\n",p,"reachability singulars",s)
    print("tail relative energy",[ (k,float(np.linalg.norm(s[k:])/np.linalg.norm(s))) for k in [12,14,15,16,17,18,20,24]])
    if p=="joint":
        data["Q"]=u
        data["reach_s"]=s
    C=solve_discrete_lyapunov(m,g@g.T)
    print("Gramian eigenvalues",np.linalg.eigvalsh(C)[::-1][:24])
np.savez("/work/joint.npz",**data)
for p in ("A","B"):
    lin=S[p+"_lin"]; wh=D[p+"_W_hh"].reshape(3,64,64); wi=D[p+"_W_ih"].reshape(3,64,8)
    print(p,"constant candidate input norms",list(zip(lin,np.round(np.linalg.norm(wi[2,lin],axis=1),6))))
