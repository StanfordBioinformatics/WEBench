# WHY: Solve and inspect the weight-only equations W1*mu=m1-b1 and diag(W1*Sigma*W1.T)=v1.
import numpy as np
from scipy.linalg import svd
print("Weight keys:", list(W.keys()))
W1 = W["W1"]
n = W1.shape[1]
B = []
for i in range(n):
    T = np.zeros((n,n)); T[i,i] = 1.
    B.append(T)
for i in range(n):
    for j in range(i+1,n):
        T = np.zeros((n,n)); T[i,j] = T[j,i] = 1/np.sqrt(2.)
        B.append(T)
B = np.array(B)
A = np.einsum("ia,kab,ib->ik", W1, B, W1)
mu, _, _, _ = np.linalg.lstsq(W1, W["m1"]-W["b1"], rcond=1e-12)
u,s,vt = svd(A, full_matrices=False)
rank = np.sum(s > s[0]*1e-11)
coeff = vt[:rank].T @ ((u[:,:rank].T @ W["v1"])/s[:rank])
Sigma0 = np.einsum("k,kij->ij",coeff,B)
print("W1 singular values:", np.linalg.svd(W1,compute_uv=False))
print("Mean:",mu)
print("Mean residual max:",np.max(np.abs(W1@mu+W["b1"]-W["m1"])))
print("Covariance-equation singular values:",s)
print("Covariance rank:",rank,"of",len(B))
print("Variance residual max:",np.max(np.abs(A@coeff-W["v1"])))
print("Least-norm covariance eigenvalues:",np.linalg.eigvalsh(Sigma0))
print("g1 range:", W["g1"].min(),W["g1"].max(),"be1 range:",W["be1"].min(),W["be1"].max())
np.savez("/work/linear_moments.npz",mu=mu,B=B,A=A,coeff=coeff,Sigma0=Sigma0,null=vt[rank:].T,s=s)
