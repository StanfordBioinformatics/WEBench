# WHY: Compute summary-based conditioning and weight-only importance diagnostics.
import numpy as np
from scipy.special import ndtr
Z = np.load("/work/source_arrays.npz")
A, M, L, b = [Z[k] for k in ("W","M","L","b")]
X = Z["X_cal"]
n,p = X.shape
m = X.mean(axis=0)
S = (X-m).T @ (X-m) / n
t, t2 = np.trace(S), np.sum(S*S)
rho = np.clip(((1-2/p)*t2+t*t)/((n+1-2/p)*(t2-t*t/p)),0,1)
# Shrink toward the pixelwise variances, not an isotropic image model.
Sr = (1-rho)*S + rho*np.diag(np.diag(S)) + 1e-5*np.eye(p)
C = Sr + np.outer(m,m)
s,Q = np.linalg.eigh(C)
C12 = (Q*np.sqrt(s))@Q.T
sv = np.linalg.svd(A@C12,compute_uv=False)
print("covariance shrinkage:",rho)
print("weighted W singular values:",sv)
print("rank24 relative squared weight residual:",np.sum(sv[24:]**2)/np.sum(sv**2))
# These are linear projections of summary statistics, not per-image activations.
projected_mean = A@m+b
projected_sd = np.sqrt(np.einsum("ij,jk,ik->i",A,Sr,A))
print("summary standardized mean quantiles:",
      np.quantile(projected_mean/projected_sd,[0,.1,.25,.5,.75,.9,1]))
print("M column norm quantiles:", np.quantile(np.linalg.norm(M,axis=0),[0,.25,.5,.75,1]))
print("L positive vs negative squared weights:",
      np.sum(np.maximum(L,0)**2), np.sum(np.minimum(L,0)**2))
print("M and L singular values:",np.linalg.svd(M,compute_uv=False),np.linalg.svd(L,compute_uv=False))
print("M-L weight product norm:", np.linalg.norm(M@L.T))
np.savez("/work/moments.npz",mean=m,cov=Sr,second=C,rho=np.array(rho))
np.save("/work/calibration.npy",X)
