# WHY: Analyze joint reachability and input-domain bounds using only derived weight matrices, not network executions.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, svdvals
a=np.load("/work/linear_analysis.npz")
L=block_diag(a["A_L"],a["B_L"])
D=np.vstack([np.column_stack([a[s+"_D"],a[s+"_b"]]) for s in ["A","B"]])
P=solve_discrete_lyapunov(L,D@D.T)
e,U=np.linalg.eigh((P+P.T)/2)
ix=np.argsort(e)[::-1]
e=e[ix]; U=U[:,ix]
print("joint reachability sqrt eigenvalues",np.sqrt(np.maximum(e,0)))
print("joint input singular",svdvals(D))
K=[]; M=D.copy()
bound=np.zeros((96,9))
for k in range(1024):
    if k<128: K.append(M.copy())
    bound+=np.abs(M)
    M=L@M
print("Krylov singular",svdvals(np.concatenate(K,axis=1)))
print("linear-domain absolute row bounds (including affine drive):",bound.sum(axis=1))
print("tail matrix norm",np.linalg.norm(M))
for s in ["A","B"]:
    LL=a[s+"_L"]; DD=np.column_stack([a[s+"_D"],a[s+"_b"]])
    pp=solve_discrete_lyapunov(LL,DD@DD.T)
    print(s,"individual reachability sqrt eig",np.sqrt(np.maximum(np.linalg.eigvalsh(pp)[::-1],0)))
np.savez("/work/reachability.npz",L=L,D=D,P=P,e=e,U=U,bound=bound)
