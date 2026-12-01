# WHY: Diagnose compressibility and derive input/output weight metrics without encoder evaluation.
import numpy as np
A=np.load("/work/source_arrays.npz")
W0=A["W"]
for k in ["W","b","M","a","L","d","D1","e1","D2","e2"]:
    t=A[k]
    print(k, "range", (t.min(),t.max()), "norm", np.linalg.norm(t))
s=np.linalg.svd(W0,compute_uv=False)
print("W singular values:",np.round(s,5))
print("rank32 relative Frobenius residual",np.sqrt(np.sum(s[32:]**2)/np.sum(s**2)))
print("b quantiles",np.quantile(A["b"],[0,.1,.25,.5,.75,.9,1]))
print("M column squared norm quantiles",np.quantile(np.sum(A["M"]**2,axis=0),[0,.1,.5,.9,1]))
print("L column squared norm quantiles",np.quantile(np.sum(A["L"]**2,axis=0),[0,.1,.5,.9,1]))
X=A["X_cal"]
print("Calibration images:")
print(X.reshape(4,8,8))
print("Pixel mean")
print(X.mean(0).reshape(8,8))
print("Pixel second moments")
print(np.mean(X**2,0).reshape(8,8))
np.save("/work/cal.npy",X)
