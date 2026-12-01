# WHY: Solve population-moment equations from the weights and inspect their identifiability; no network inputs are evaluated.
import numpy as np
from scipy.linalg import svd

W1 = np.asarray(W["W1"])
b1 = np.asarray(W["b1"])
m1 = np.asarray(W["m1"])
v1 = np.asarray(W["v1"])

mu, _, rank_mu, s_mu = np.linalg.lstsq(W1, m1-b1, rcond=None)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
B = np.zeros((78,12,12))
for k,(i,j) in enumerate(pairs):
    if i == j:
        B[k,i,j] = 1.
    else:
        B[k,i,j] = B[k,j,i] = 1/np.sqrt(2.)
A = np.einsum("ni,kij,nj->nk", W1, B, W1)
U,s,Vt = svd(A, full_matrices=True)
print("mean:", mu)
print("mean rank, max residual:", rank_mu, np.max(np.abs(W1@mu+b1-m1)))
print("W1 singular values:", s_mu)
print("covariance-constraint singular values:", s)
print("moment ranges: v1", (v1.min(),v1.max()), "v2", (W["v2"].min(),W["v2"].max()))
np.savez("/work/linear_analysis.npz", mu=mu, B=B, A=A, U=U, s=s, Vt=Vt)
