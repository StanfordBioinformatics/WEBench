# WHY: Inspect source covariance and deployment moments to assess identifiability of the stated sensor transformation.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print("keys:", list(W.keys()))
np.savez('/work/source_arrays.npz', **{k: np.asarray(v) for k,v in W.items()})
mu=np.asarray(W['mu'])
P=np.asarray(W['P'])
C=np.linalg.inv(P) @ np.linalg.inv(P).T
X=np.asarray(W['deploy_x'])
D=np.cov(X, rowvar=False, bias=True)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("planes", W['planes'])
print("mu", mu)
print("deploy mean", X.mean(axis=0))
print("source covariance eigenvalues", np.linalg.eigvalsh(C))
print("deploy covariance eigenvalues", np.linalg.eigvalsh(D))
print("C", C)
print("D", D)
for k in ['W1','b1','W2','b2','W3','b3']:
    a=np.asarray(W[k])
    print(k, "norm", np.linalg.norm(a), "min/max", a.min(), a.max())
print("deploy_x",X)
