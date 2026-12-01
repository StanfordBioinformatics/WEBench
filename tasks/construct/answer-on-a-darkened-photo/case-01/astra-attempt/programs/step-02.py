# WHY: Measure ranks, spatial energy, and channel collinearity directly from weights.
import numpy as np
Z=np.load('/work/source_weights.npz')
for i in range(1,7):
    w=Z[f'conv{i}_w']; b=Z[f'conv{i}_b']
    m=w.reshape(w.shape[0],-1)
    s=np.linalg.svd(m,compute_uv=False)
    print('\nCONV',i)
    print('energy by spatial offset', np.round(np.sum(w*w,axis=(0,1))/np.sum(w*w),3))
    print('sum-kernel norm / tensor norm',np.linalg.norm(w.sum((2,3)))/np.linalg.norm(w))
    print('rank energy',[(r,round(float(np.sum(s[:r]**2)/np.sum(s*s)),3)) for r in [8,16,24,32,48,64] if r<=len(s)])
    n=np.linalg.norm(m,axis=1)
    corr=m@m.T/np.outer(n,n); np.fill_diagonal(corr,-2)
    print('nearest positive cos quantiles',np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3))
    print('bias/norm quantiles',np.round(np.quantile(b/n,[0,.1,.25,.5,.75,.9,1]),3))
for k in ['fc1_w','fc2_w']:
    s=np.linalg.svd(Z[k],compute_uv=False)
    print(k, 'singular values',np.round(s[:25],3))
print('conv1 channel sums')
print(np.round(Z['conv1_w'].sum((2,3)),3))
print('conv1 biases',np.round(Z['conv1_b'],3))
print('fc1 biases',np.round(np.quantile(Z['fc1_b'],[0,.25,.5,.75,1]),3))
