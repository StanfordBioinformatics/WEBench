# WHY: Compute weight-only importance measures and matrix spectra; no network activations are computed.
import numpy as np
z=np.load('/work/source_weights.npz')
w,b,m,l,d1,e1,d2,e2=[z[k] for k in ['W','b','M','L','D1','e1','D2','e2']]
print('Decoder output row norms:\n',np.linalg.norm(d2,axis=1).reshape(8,8))
print('Encoder input column norms:\n',np.linalg.norm(w,axis=0).reshape(8,8))
print('D2 singular values:',np.linalg.svd(d2,compute_uv=False))
print('D2 D1 singular values:',np.linalg.svd(d2@d1,compute_uv=False))
print('Mean-head row norms:',np.linalg.norm(m,axis=1))
print('Logvariance-head row norms:',np.linalg.norm(l,axis=1))
sal=np.sum(m*m,axis=0)+np.sum(l*l,axis=0)
print('Hidden importance quantiles:',np.quantile(sal,[0,.1,.25,.5,.75,.9,1]))
print('W row norms quantiles:',np.quantile(np.linalg.norm(w,axis=1),[0,.1,.25,.5,.75,.9,1]))
print('W row-sum quantiles:',np.quantile(w.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print('Linear decoder offset:\n',(d2@e1+e2).reshape(8,8))
