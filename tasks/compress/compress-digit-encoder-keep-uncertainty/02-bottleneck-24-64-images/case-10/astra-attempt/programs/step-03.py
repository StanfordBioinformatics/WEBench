# WHY: Compute only weight decompositions and calibration summary statistics; prepare inputs without evaluating them.
import numpy as np
s = np.load("/work/source_arrays.npz")
W0, X = s["W"], s["X_cal"]
m = X.mean(axis=0)
C = (X-m).T @ (X-m) / len(X)
S = X.T @ X / len(X)
np.savez("/work/summaries.npz", mean=m, cov=C, second=S)
for name, A in [("W",W0), ("input second moment", S), ("input covariance", C),
                ("M",s["M"]), ("L",s["L"])]:
    sv = np.linalg.svd(A,compute_uv=False)
    print(name, np.round(sv,5))
    if name=="W":
        print("rank24 discarded squared-norm fraction", np.sum(sv[24:]**2)/np.sum(sv**2))
print("pixel means:\n", np.round(m.reshape(8,8),3))
print("pixel variances:\n", np.round(np.diag(C).reshape(8,8),3))
for i in range(8):
    np.save(f"/work/cal8_{i}.npy", X[8*i:8*(i+1)])
for i in range(16):
    np.save(f"/work/cal4_{i}.npy", X[4*i:4*(i+1)])
