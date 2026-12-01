# WHY: Inspect the supplied arrays and ranks of the linear equations for Gaussian mean and covariance.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.asarray(W["W1"])
b = np.asarray(W["b1"])
m = np.asarray(W["m1"])
v = np.asarray(W["v1"])
pairs = [(i,j) for i in range(12) for j in range(i,12)]
Q = np.column_stack([A[:,i]*A[:,j]*(1.0 if i==j else 2.0) for i,j in pairs])
sa = np.linalg.svd(A, compute_uv=False)
sq = np.linalg.svd(Q, compute_uv=False)
print("W1 singular values:", sa)
print("Covariance design singular values:", sq)
print("Moment ranges:", (m.min(),m.max()), (v.min(),v.max()))
mu, _, rank_a, _ = np.linalg.lstsq(A, m-b, rcond=None)
theta, _, rank_q, _ = np.linalg.lstsq(Q, v, rcond=None)
S = np.zeros((12,12))
for (i,j),t in zip(pairs,theta):
    S[i,j]=S[j,i]=t
print("ranks:", rank_a, rank_q)
print("Mean residual max:", np.max(np.abs(A@mu+b-m)))
print("Variance residual max:", np.max(np.abs(Q@theta-v)))
print("mu:",mu)
print("Sigma:",S)
print("Sigma eigenvalues:",np.linalg.eigvalsh(S))
np.savez("/work/initial.npz", mu=mu, Sigma=S)
