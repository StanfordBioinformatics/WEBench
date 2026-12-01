# WHY: Analyze joint reachability and observability using only derived weight matrices and Lyapunov equations.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
d=np.load("/work/linear_parts.npz")
F=block_diag(d["A_F"],d["B_F"])
G=np.vstack([d["A_G"],d["B_G"]])
b=np.r_[d["A_D"],d["B_D"]]
C=block_diag(d["A_C"],d["B_C"])
Gaug=np.column_stack([G,b])
P=solve_discrete_lyapunov(F,Gaug@Gaug.T)
P=(P+P.T)/2
ev,U=np.linalg.eigh(P)
idx=np.argsort(ev)[::-1]; ev=ev[idx]; U=U[:,idx]
print("Joint reachability Gramian eigenvalues:\n",ev)
Q=solve_discrete_lyapunov(F.T,C.T@C)
Q=(Q+Q.T)/2
R=U*np.sqrt(np.maximum(ev,0))[None,:]
hsv=np.linalg.svd(np.linalg.cholesky(Q).T@R,compute_uv=False)
print("Hankel singular values:\n",hsv)
for rank in (16,18,20,24,30,32,36,40,42):
    U1=U[:,:rank]
    print("rank",rank,
          "G residual",np.linalg.norm(Gaug-U1@(U1.T@Gaug)),
          "invariance residual",np.linalg.norm(F@U1-U1@(U1.T@F@U1)),
          "weighted residual",np.linalg.norm((F@U1-U1@(U1.T@F@U1))*np.sqrt(np.maximum(ev[:rank],0))))
for p in ("A","B"):
    f=d[p+"_F"]; g=np.column_stack([d[p+"_G"],d[p+"_D"]])
    pgram=solve_discrete_lyapunov(f,g@g.T)
    print(p,"reachability eigenvalues",np.linalg.eigvalsh((pgram+pgram.T)/2)[::-1])
np.savez("/work/joint_linear.npz",F=F,G=G,b=b,C=C,P=P,Q=Q,ev=ev,U=U,hsv=hsv)
