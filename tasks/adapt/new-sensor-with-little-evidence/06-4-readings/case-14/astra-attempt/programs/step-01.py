# WHY: Inspect weight geometry and supplied-data summary statistics to assess sensor calibration.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, 'range',float(a.min()),float(a.max()),'norm',float(np.linalg.norm(a)))
mu=np.asarray(W['mu']); P=np.asarray(W['P']); X=np.asarray(W['deploy_x'])
C=np.linalg.inv(P) @ np.linalg.inv(P).T
ev,U=np.linalg.eigh(C)
print('mu',mu)
print('planes',W['planes'])
print('source covariance eigenvalues',ev)
print('source coordinate std',np.sqrt(np.diag(C)))
print('source correlation',np.round(C / np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:]),3))
print('deployment mean',X.mean(0))
print('deployment std',X.std(0))
print('deployment centered singular values',np.linalg.svd(X-X.mean(0),compute_uv=False))
np.savez('/work/source.npz',**{k:np.asarray(W[k]) for k in ['mu','P','W1','b1','W2','b2','W3','b3']})
np.savez('/work/evidence.npz',planes=W['planes'],deploy_x=X,C=C)
