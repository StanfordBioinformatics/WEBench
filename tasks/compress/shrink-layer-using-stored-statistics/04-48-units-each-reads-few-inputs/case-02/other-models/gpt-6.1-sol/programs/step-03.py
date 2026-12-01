# WHY: Build the linear covariance constraints and inspect their nullspace using weights only.
import numpy as np
from scipy.linalg import null_space
w=np.load("/work/source_weights.npz")
A=w["W1"]
ij=np.triu_indices(12)
basis=np.zeros((78,12,12))
for k,(i,j) in enumerate(zip(*ij)):
    if i==j:
        basis[k,i,j]=1.
    else:
        basis[k,i,j]=basis[k,j,i]=1/np.sqrt(2.)
F=np.einsum("ai,kij,aj->ak",A,basis,A)
u,s,vt=np.linalg.svd(F,full_matrices=True)
rank=np.sum(s>s[0]*1e-12)
q0=vt[:rank].T @ ((u[:,:rank].T@w["v1"])/s[:rank])
S0=np.einsum("k,kij->ij",q0,basis)
Nb=vt[rank:].T
N=np.einsum("kp,kij->pij",Nb,basis)
print("constraint singular values:",s)
print("rank:",rank,"null dimension:",N.shape[0])
print("S0:\n",S0)
print("S0 eigenvalues:",np.linalg.eigvalsh(S0))
print("linear relative residual:",np.linalg.norm(F@q0-w["v1"])/np.linalg.norm(w["v1"]))
print("W1:\n",np.array2string(A,precision=4,suppress_small=True,max_line_width=150))
np.savez("/work/covariance_linear.npz",S0=S0,N=N,F=F,basis=basis,Nb=Nb,q0=q0)
