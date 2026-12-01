# WHY: Use Krylov products of weight-derived matrices to identify a shared linear realization, without evaluating network behavior.
import numpy as np
from scipy.linalg import block_diag
s=np.load("/work/linear_parts.npz")
M=block_diag(s["A_M"],s["B_M"])
N=np.vstack([s["A_N"],s["B_N"]])
d=np.r_[s["A_d"],s["B_d"]]
G=np.column_stack([N,d])
blocks=[]; P=G.copy()
for k in range(128):
    blocks.append(P); P=M@P
K=np.concatenate(blocks,axis=1)
U,sv,_=np.linalg.svd(K,full_matrices=False)
np.set_printoptions(precision=10,suppress=True,linewidth=160)
print("joint controllability singular values",sv)
for p in ("A","B"):
    mp=s[p+"_M"]; gp=np.column_stack([s[p+"_N"],s[p+"_d"]])
    kk=[]; pp=gp.copy()
    for k in range(128):
        kk.append(pp); pp=mp@pp
    print(p,"individual singular values",np.linalg.svd(np.concatenate(kk,axis=1),compute_uv=False))
for rank in (16,17,18,19,20,24):
    Q=U[:,:rank]
    print("rank",rank,"G residual",np.linalg.norm(G-Q@(Q.T@G)),
          "invariance residual",np.linalg.norm(M@Q-Q@(Q.T@M@Q)),
          "C projection residual",np.linalg.norm(block_diag(s["A_C"],s["B_C"])@(K-Q@(Q.T@K))))
np.savez("/work/shared_linear.npz",M=M,N=N,d=d,U=U,sv=sv)
