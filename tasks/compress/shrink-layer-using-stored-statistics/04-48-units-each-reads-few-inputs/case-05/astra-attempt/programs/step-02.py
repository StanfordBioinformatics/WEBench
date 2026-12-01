# WHY: Analyze weight directions and verify population-mean identities; no inputs or activations are evaluated.
import numpy as np
from scipy.special import ndtr
D = np.load('/work/source_weights.npz')
A = D['W1'] / np.sqrt(D['v1'])[:, None]
_, s, _ = np.linalg.svd(A, full_matrices=False)
print("Standardized W1 singular values:", s)
N = A / np.linalg.norm(A, axis=1, keepdims=True)
C = N @ N.T
groups = []
for i in range(48):
    if not any(i in g for g in groups):
        groups.append(np.where(np.abs(C[i]) > 1-1e-10)[0].tolist())
print("Parallel row groups:", groups)
print("Standardized row norms:", np.linalg.norm(A, axis=1))
mu = np.linalg.lstsq(D['W1'], D['m1']-D['b1'], rcond=None)[0]
print("Input mean reconstruction residual:", np.max(np.abs(D['W1']@mu+D['b1']-D['m1'])))
a = D['be1'] / D['g1']
mh = D['g1'] * (np.exp(-a*a/2)/np.sqrt(2*np.pi) + a*ndtr(a))
print("Second-layer analytic mean residual:", np.max(np.abs(D['W2']@mh+D['b2']-D['m2'])))
# Use an orthonormal symmetric-matrix basis for covariance constraints.
B = []
for i in range(12):
    for j in range(i,12):
        M = np.zeros((12,12))
        M[i,j] = M[j,i] = 1 if i == j else 1/np.sqrt(2)
        B.append(M)
B = np.array(B)
T = np.einsum('ni,kij,nj->nk', A, B, A)
sv = np.linalg.svd(T, compute_uv=False)
print("Standardized covariance constraint singular values:", sv)
print("Unique standardized direction correlations in Euclidean metric:")
print(np.round(C[np.ix_([g[0] for g in groups],[g[0] for g in groups])],3))
np.savez('/work/moment_setup.npz', A=A, basis=B, T=T, mu=mu, mh=mh)
