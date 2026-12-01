# WHY: Use only weight products and Lyapunov equations to find a shared low-dimensional linear realization.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
D=np.load("/work/structure.npz")
L=block_diag(D["A_L"],D["B_L"])
G=np.vstack([np.column_stack([D[p+"_U"],D[p+"_d"]]) for p in ("A","B")])
O=block_diag(D["A_O"],D["B_O"])
for p,M,N in [("A",D["A_L"],np.column_stack([D["A_U"],D["A_d"]])),
              ("B",D["B_L"],np.column_stack([D["B_U"],D["B_d"]])),
              ("joint",L,G)]:
    P=solve_discrete_lyapunov(M,N@N.T)
    vals=np.linalg.eigvalsh((P+P.T)/2)[::-1]
    print(p,"sqrt controllability Gramian eig",np.sqrt(np.maximum(vals,0)))
    X=N.copy(); blocks=[]
    for k in range(64):
        blocks.append(X); X=M@X
    U,s,Vh=np.linalg.svd(np.hstack(blocks),full_matrices=False)
    print(p,"Krylov singulars",s)
    if p=="joint":
        np.savez("/work/joint_linear.npz",L=L,G=G,O=O,Q=U,s=s,P=P)
        for rank in (16,20,24,28,32):
            Q=U[:,:rank]
            print("rank",rank,"input residual",np.linalg.norm(G-Q@(Q.T@G)),
                  "invariance residual",np.linalg.norm(L@Q-Q@(Q.T@L@Q)),
                  "output transfer residual",np.linalg.norm(O@(np.eye(96)-Q@Q.T)@np.hstack(blocks)))
