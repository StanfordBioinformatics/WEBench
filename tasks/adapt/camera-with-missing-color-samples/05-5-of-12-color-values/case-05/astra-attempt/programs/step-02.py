# WHY: Recover patch moment estimates from conv1 weights and stored BN parameters only;
# no images are generated and no network is run.
import numpy as np
from scipy.optimize import lsq_linear
Z = np.load("/work/source_arrays.npz")
A = Z["conv1_w"].reshape(96,12)
v = Z["bn1_var"]
m = Z["bn1_mean"]
mu_full = np.linalg.lstsq(A,m,rcond=None)[0]
B = A.reshape(96,3,4).sum(axis=2)
mu_rgb = np.linalg.lstsq(B,m,rcond=None)[0]
print("Unrestricted patch mean:\n",mu_full.reshape(3,2,2))
print("Stationary RGB mean (standardized):",mu_rgb)
print("Mean residual RMS (full, stationary):",
      np.sqrt(np.mean((A@mu_full-m)**2)),
      np.sqrt(np.mean((B@mu_rgb-m)**2)))
# Orthonormal 2x2 spatial modes: DC, horizontal, vertical, diagonal.
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
Ah = np.einsum("ncs,rs->nrc", A.reshape(96,3,4),H)
pairs=[(c,d) for c in range(3) for d in range(c,3)]
F=np.array([Ah[:,r,c]*Ah[:,r,d]*(1 if c==d else 2)
            for r in range(4) for c,d in pairs]).T
theta = np.linalg.lstsq(F,v,rcond=None)[0]
covs=np.zeros((4,3,3))
for r in range(4):
    for j,(c,d) in enumerate(pairs):
        covs[r,c,d]=covs[r,d,c]=theta[6*r+j]
print("Stationary moment design condition:",np.linalg.cond(F))
print("Moment-fit variance RMSE:",np.sqrt(np.mean((F@theta-v)**2)))
print("Median relative absolute residual:",np.median(np.abs(F@theta-v)/v))
for r in range(4):
    print("Mode",r,"covariance:\n",covs[r],
          "\n eigenvalues:",np.linalg.eigvalsh(covs[r]))
# Also inspect the unconstrained 78-parameter covariance solve.
p12=[(c,d) for c in range(12) for d in range(c,12)]
F12=np.array([A[:,c]*A[:,d]*(1 if c==d else 2) for c,d in p12]).T
theta12=np.linalg.lstsq(F12,v,rcond=None)[0]
cov12=np.zeros((12,12))
for value,(c,d) in zip(theta12,p12):
    cov12[c,d]=cov12[d,c]=value
print("Full covariance fit RMSE:",np.sqrt(np.mean((F12@theta12-v)**2)))
print("Full covariance eigenvalues:",np.linalg.eigvalsh(cov12))
np.savez("/work/moment_diagnostics.npz",H=H,mu=mu_rgb,F=F,covs=covs,mu_full=mu_full,cov12=cov12)
