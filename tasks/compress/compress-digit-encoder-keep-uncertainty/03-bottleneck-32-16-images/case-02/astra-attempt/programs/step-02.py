# WHY: Compute weight spectra and input summary statistics to design analytic low-rank approximations.
import numpy as np
s = np.load("/work/source_arrays.npz")
A, X = s["W"], s["X_cal"]
mean = X.mean(axis=0)
C = X.T @ X / len(X)
Cd = s["D2"] @ s["D2"].T
def spectrum(name, A):
    sv = np.linalg.svd(A, compute_uv=False)
    print(name, "singular values:", np.round(sv, 5))
    print("residual energy fractions", {r: float(np.sum(sv[r:]**2)/np.sum(sv**2)) for r in [8,16,24,32,40,48] if r<len(sv)})
spectrum("W", A)
spectrum("D2", s["D2"])
spectrum("X_cal", X)
print("calibration mean:\n", mean.reshape(8,8).round(3))
print("calibration second-moment diagonal:\n", np.diag(C).reshape(8,8).round(3))
print("W column energy:\n", (A*A).sum(axis=0).reshape(8,8).round(3))
print("D2 row energy:\n", np.diag(Cd).reshape(8,8).round(3))
print("head column-norm statistics:")
for k in ["M","L"]:
    n = np.linalg.norm(s[k],axis=0)
    print(k, np.quantile(n,[0,.1,.5,.9,1]))
print("bias statistics", np.quantile(s["b"], [0,.1,.25,.5,.75,.9,1]))
np.save("/work/calibration.npy", X)
np.savez("/work/moments.npz", mean=mean, C=C, Cd=Cd)
