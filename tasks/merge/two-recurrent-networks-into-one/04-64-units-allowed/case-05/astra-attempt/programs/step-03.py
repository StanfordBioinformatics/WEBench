# WHY: Compute weight-only Gramians to identify a shared low-dimensional linear subsystem.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, eigh
S=np.load("/work/sources.npz"); Z=np.load("/work/structure.npz")
d={}
cs=[]; ds=[]; ms=[]
for p in ["A","B"]:
    L=Z[p+"_L"]; N=Z[p+"_N"]
    wh=S[p+"_W_hh"].reshape(3,64,64)
    C=np.vstack([wh[g][np.ix_(N,L)] for g in range(3)]+[S[p+"_V"][:,L]])
    M=Z[p+"_M"]; D=np.column_stack([Z[p+"_D"],Z[p+"_f"]])
    P=solve_discrete_lyapunov(M,D@D.T)
    Q=solve_discrete_lyapunov(M.T,C.T@C)
    ev,U=eigh((P+P.T)/2)
    root=U*np.sqrt(np.maximum(ev,0))
    hsv=np.sqrt(np.maximum(eigh(root.T@Q@root,eigvals_only=True),0))[::-1]
    print(p,"reachability eigenvalues",ev[::-1])
    print(p,"Hankel singular values",hsv)
    print(p,"observable eigenvalues",eigh((Q+Q.T)/2,eigvals_only=True)[::-1])
    d[p+"_C"]=C
    cs.append(C);ds.append(D);ms.append(M)
M=block_diag(*ms);D=np.vstack(ds);C=block_diag(*cs)
P=solve_discrete_lyapunov(M,D@D.T)
Q=solve_discrete_lyapunov(M.T,C.T@C)
ev,U=eigh((P+P.T)/2);root=U*np.sqrt(np.maximum(ev,0))
hsv=np.sqrt(np.maximum(eigh(root.T@Q@root,eigvals_only=True),0))[::-1]
print("JOINT reachability eigenvalues",ev[::-1])
print("JOINT HSV",hsv)
for key,val in [("M",M),("D",D),("C",C),("P",P),("Q",Q),("reach_eig",ev),("reach_vec",U)]:
    d[key]=val
np.savez("/work/linear_analysis.npz",**d)
