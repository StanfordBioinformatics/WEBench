# WHY: Compute weight-only reachability Gramians and invariant-subspace residuals for an analytic shared-state reduction.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, eigh, svdvals
S=np.load("/work/structure.npz")
F=block_diag(S["A_F"],S["B_F"])
G=np.vstack([S["A_G"],S["B_G"]])
b=np.concatenate([(1-S[p+"_z"])*S[p+"_b"] for p in ["A","B"]])
K=np.column_stack([G,b])
P=solve_discrete_lyapunov(F,K@K.T)
e,U=eigh((P+P.T)/2)
e=e[::-1]; U=U[:,::-1]
print("Joint reachability square-root eigenvalues:")
print(np.sqrt(np.maximum(e,0)))
for p in ["A","B"]:
    kp=np.column_stack([S[p+"_G"],(1-S[p+"_z"])*S[p+"_b"]])
    pp=solve_discrete_lyapunov(S[p+"_F"],kp@kp.T)
    print(p,"reachability square-root eigenvalues",np.sqrt(np.maximum(eigh(pp,eigvals_only=True)[::-1],0)))
for n in [16,18,19,20,21,22,24,25,26,27]:
    q=U[:,:n]
    print("n",n,"input residual",np.linalg.norm(K-q@(q.T@K)),
          "invariance residual",np.linalg.norm(F@q-q@(q.T@F@q)),
          "tail sqrt",np.sqrt(np.maximum(e[n:],0).sum()))
print("F max abs",np.abs(F).max(),"K max",np.abs(K).max())
np.savez("/work/reduction.npz",F=F,G=G,b=b,P=P,U=U,e=e)
