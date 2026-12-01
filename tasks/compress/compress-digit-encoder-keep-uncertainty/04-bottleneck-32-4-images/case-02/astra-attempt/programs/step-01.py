# WHY: Inspect tensor shapes, weight spectra, and permitted calibration summary statistics; no network is evaluated.
import os
import numpy as np
from scipy.linalg import svdvals
print(type(W))
print(list(W.keys()))
os.makedirs('/work', exist_ok=True)
np.savez('/work/source_arrays.npz', **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    v=np.asarray(v)
    print(k, v.shape, "range", (v.min(),v.max()), "norm",np.linalg.norm(v))
A=np.asarray(W['W'])
s=svdvals(A)
print("W singular values:",np.round(s,5))
print("rank32 relative squared Frobenius residual:",np.sum(s[32:]**2)/np.sum(s**2))
for k in ['M','L','D1','D2']:
    print(k, "singular values",np.round(svdvals(W[k]),5))
X=np.asarray(W['X_cal'])
print("calibration mean image:\n",np.round(X.mean(0).reshape(8,8),3))
print("calibration second moment diagonal:\n",np.round((X*X).mean(0).reshape(8,8),3))
print("W column norms:\n",np.round(np.linalg.norm(A,axis=0).reshape(8,8),3))
print("D2 row norms:\n",np.round(np.linalg.norm(W['D2'],axis=1).reshape(8,8),3))
np.save('/work/calibration.npy', X)
