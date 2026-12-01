# WHY: Analyze weight-derived controllability and invariant subspaces to find a shared low-dimensional linear realization.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, eig, svdvals
L=np.load("/work/linear_banks.npz")
for p in ["A","B"]:
    M=L[p+"_M"]; U=L[p+"_U"]; d=L[p+"_d"]; C=L[p+"_C"]
    U1=np.column_stack([U,d])
    Q=solve_discrete_lyapunov(M,U1@U1.T)
    ev=np.linalg.eigvalsh((Q+Q.T)/2)[::-1]
    print(p,"reachability Gramian eigenvalues",ev)
    vals,R=eig(M)
    inputs=np.linalg.solve(R,U1)
    print(p,"modal input strengths (eigenvalue, norm):")
    for k in np.argsort(vals.real):
        print(np.round(vals[k],8), "%.5g"%np.linalg.norm(inputs[k]))
    K=[]; P=U1.copy()
    for _ in range(64):
        K.append(P)
        P=M@P
    K=np.column_stack(K)
    print(p,"controllability singular values",svdvals(K))
MA=L["A_M"]; MB=L["B_M"]; UA=np.column_stack([L["A_U"],L["A_d"]]); UB=np.column_stack([L["B_U"],L["B_d"]])
from scipy.linalg import block_diag
M=block_diag(MA,MB); U=np.vstack([UA,UB])
Q=solve_discrete_lyapunov(M,U@U.T)
ev=np.linalg.eigvalsh((Q+Q.T)/2)[::-1]
print("Joint reachability Gramian eigenvalues",ev)
np.savez("/work/joint_linear.npz",M=M,U=U,Q=Q)
