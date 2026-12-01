# WHY: Compute controllability subspaces from weight-derived matrices, not from input sequences or activations.
import numpy as np
import scipy.linalg as la
D=np.load("/work/linear_analysis.npz"); S=np.load("/work/sources.npz")
np.set_printoptions(precision=9,suppress=True,linewidth=180)
mats={}
for p in ("A","B","joint"):
    if p=="joint":
        M=la.block_diag(D["A_M"],D["B_M"])
        N=np.vstack([D["A_N"],D["B_N"]])
        d=np.r_[D["A_d"],D["B_d"]]
    else:
        M=D[p+"_M"];N=D[p+"_N"];d=D[p+"_d"]
    B=np.column_stack([N,d])
    blocks=[B]
    for t in range(63): blocks.append(M@blocks[-1])
    K=np.concatenate(blocks,axis=1)
    U,s,VT=la.svd(K,full_matrices=False)
    G=la.solve_discrete_lyapunov(M,B@B.T)
    print("\n",p,"K singular values",s)
    print("Gramian sqrt eigenvalues",np.sqrt(np.maximum(la.eigvalsh(G),0))[::-1])
    for k in (16,18,20,22,24,28,32):
        if k>=len(M):continue
        Q=U[:,:k]
        print("k",k,"input residual",la.norm(B-Q@(Q.T@B))/la.norm(B),
              "invariance residual",la.norm(M@Q-Q@(Q.T@M@Q)),
              "spectral radius",max(abs(la.eigvals(Q.T@M@Q))))
    mats.update({p+"_M":M,p+"_N":N,p+"_d":d,p+"_U":U,p+"_s":s,p+"_G":G})
np.savez("/work/subspaces.npz",**mats)
