# WHY: Analyze linear moment equations encoded in the weights, without evaluating any network input.
import numpy as np
from scipy.special import ndtr
d = np.load("/work/source_weights.npz")
A = d["W1"]
p = A.shape[1]
ii, jj = np.triu_indices(p)
B = np.zeros((len(ii), p, p))
for k, (i,j) in enumerate(zip(ii,jj)):
    B[k,i,j] = B[k,j,i] = 1.0 if i == j else 1/np.sqrt(2)
M = np.einsum("ni,kij,nj->nk", A, B, A)
scale = d["v1"]
Mn = M/scale[:,None]
q = np.linalg.lstsq(Mn, np.ones(48), rcond=None)[0]
S = np.einsum("k,kij->ij", q, B)
mu = np.linalg.lstsq(A, d["m1"]-d["b1"], rcond=None)[0]
g = d["g1"]
alpha = d["be1"]/g
mh = g*(np.exp(-alpha**2/2)/np.sqrt(2*np.pi)+alpha*ndtr(alpha))
print("W1 singular values:", np.linalg.svd(A, compute_uv=False))
print("variance constraint singular values:", np.linalg.svd(Mn, compute_uv=False))
print("minimum-norm covariance eigenvalues:", np.linalg.eigvalsh(S))
print("mean equation relative residual:", np.linalg.norm(A@mu+d["b1"]-d["m1"])/np.linalg.norm(d["m1"]))
print("analytic second-layer mean relative residual:", np.linalg.norm(d["W2"]@mh+d["b2"]-d["m2"])/np.linalg.norm(d["m2"]))
print("mu:", mu)
np.savez("/work/moment_setup.npz", B=B, M=M, Mn=Mn, S0=S, mu=mu, mh=mh, q0=q)
