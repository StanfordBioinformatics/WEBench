# WHY: Inspect supplied arrays and the covariance encoded by P; compute only data summary statistics.
import numpy as np, os
from scipy.linalg import eigh
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
os.makedirs('/work',exist_ok=True)
np.savez('/work/source_arrays.npz', **{k:np.asarray(W[k]) for k in W})
P = np.asarray(W['P'])
Pinv = np.linalg.inv(P)
C = Pinv @ Pinv.T
X = np.asarray(W['deploy_x'])
m = X.mean(axis=0)
S = (X-m).T @ (X-m) / len(X)
np.set_printoptions(precision=5,suppress=True, linewidth=160)
print("planes",W['planes'])
print("mu",W['mu'])
print("deploy mean",m)
print("C eigenvalues",eigh(C,eigvals_only=True))
print("S eigenvalues",eigh(S,eigvals_only=True))
print("C",C)
print("S",S)
np.savez('/work/moments.npz',C=C,m=m,S=S)
