# WHY: Inspect weight geometry and supplied-input summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
np.savez('/work/source_arrays.npz', **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    v=np.asarray(v)
    print(k, v.shape, 'min/max', float(v.min()), float(v.max()), 'norm', float(np.linalg.norm(v)))
A=np.asarray(W['W'])
X=np.asarray(W['X_cal'])
mean=X.mean(axis=0)
C=X.T@X/len(X)
cov=C-np.outer(mean,mean)
np.savez('/work/input_summary.npz', mean=mean, second_moment=C, covariance=cov)
print('W singular values:', np.linalg.svd(A,compute_uv=False))
print('input second-moment eigenvalues:',np.linalg.eigvalsh(C)[::-1])
print('input covariance eigenvalues:',np.linalg.eigvalsh(cov)[::-1])
print('M row norms:', np.linalg.norm(W['M'],axis=1))
print('L row norms:', np.linalg.norm(W['L'],axis=1))
print('bias quantiles:', np.quantile(W['b'],[0,.1,.25,.5,.75,.9,1]))
np.save('/work/cal.npy',X)
