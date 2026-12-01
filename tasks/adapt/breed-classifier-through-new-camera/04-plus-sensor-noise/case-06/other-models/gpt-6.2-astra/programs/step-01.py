# WHY: Inspect the specified camera transformation and source weight statistics to inform an analytic inverse.
import numpy as np
for k in W:
    a=W[k]
    if k.startswith('cam'):
        print(k,a)
    else:
        print(k,a.shape,'rms',np.mean(a*a)**.5,'range',a.min(),a.max())
print('mix singular values',np.linalg.svd(W['cam_mix'])[1])
w=W['conv1_w']
print('conv1 channels: weight norm, spatial sums by color, bias')
print(np.round(np.c_[np.linalg.norm(w.reshape(32,-1),axis=-1),w.sum(axis=(2,3)),W['conv1_b']],3))
