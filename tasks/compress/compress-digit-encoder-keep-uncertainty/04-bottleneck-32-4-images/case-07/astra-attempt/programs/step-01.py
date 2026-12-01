# WHY: Inspect the supplied arrays, weight spectra, and calibration summary statistics without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W.keys():
    v=np.asarray(W[k])
    print(k, v.shape, float(v.min()),float(v.max()),float(np.linalg.norm(v)))
np.savez('/work/source_weights.npz', **{k:np.asarray(W[k]) for k in W.keys()})
w=np.asarray(W['W'])
s=np.linalg.svd(w,compute_uv=False)
print('W singular values:',s)
print('Tail energy fraction:',np.sum(s[32:]**2)/np.sum(s**2))
x=np.asarray(W['X_cal'])
print('Calibration mean:\n',x.mean(axis=0).reshape(8,8))
print('Calibration second moments:\n',(x*x).mean(axis=0).reshape(8,8))
print('Files:',os.listdir('/work'))
