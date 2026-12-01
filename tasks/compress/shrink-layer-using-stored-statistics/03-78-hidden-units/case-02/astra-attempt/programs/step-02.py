# WHY: Recover Gaussian mean/covariance from population normalisation identities, using only supplied weights.
import numpy as np
from scipy.linalg import svdvals

w = np.load("/work/source_weights.npz")
A = w["W1"]
d = A.shape[1]
mu, _, _, _ = np.linalg.lstsq(A, w["m1"] - w["b1"], rcond=None)
pairs = [(i,j) for i in range(d) for j in range(i,d)]
An = A / np.sqrt(w["v1"])[:, None]
T = np.column_stack([(1 if i == j else 2)*An[:,i]*An[:,j] for i,j in pairs])
sv = svdvals(T)
theta = np.linalg.solve(T, np.ones(A.shape[0]))
Sigma = np.zeros((d,d))
for val, (i,j) in zip(theta,pairs):
    Sigma[i,j] = Sigma[j,i] = val

print("mean-equation max residual:", np.max(np.abs(A@mu + w["b1"] - w["m1"])))
print("covariance design singular values:", sv)
print("covariance design condition:", sv[0]/sv[-1])
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("relative variance residual:", np.max(np.abs(np.einsum("ij,jk,ik->i",A,Sigma,A)/w["v1"] - 1)))
R = An @ Sigma @ An.T
R = (R+R.T)/2
print("correlation diagonal error:", np.max(np.abs(np.diag(R)-1)))
print("off-diagonal correlation range:", R[np.triu_indices(78,1)].min(), R[np.triu_indices(78,1)].max())
print("mu:", mu)
np.savez("/work/gaussian_law.npz", mu=mu, Sigma=Sigma, R=R)
