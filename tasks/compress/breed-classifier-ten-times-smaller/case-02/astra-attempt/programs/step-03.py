# WHY: Measure kernel tensor structure, channel similarities, and residual strength without evaluating inputs.
import numpy as np
W=np.load('/work/source_weights.npz')
for l in range(1,7):
    a=W[f'conv{l}_w']; b=W[f'conv{l}_b']
    n=np.linalg.norm(a.reshape(len(a),-1),axis=1)
    z=a.reshape(len(a),-1)/n[:,None]
    cor=z@z.T; np.fill_diagonal(cor,-1)
    spatial=(a*a).sum(axis=(0,1)); spatial/=spatial.sum()
    r1=[]; r2=[]
    for i in range(a.shape[1]):
        s=np.linalg.svd(a[:,i].reshape(len(a),-1),compute_uv=False)
        r1.append(s[0]**2); r2.append(np.sum(s[:2]**2))
    dc=a.sum(axis=(-1,-2))
    print('\nCONV',l)
    print('norm quantiles',np.round(np.quantile(n,[0,.1,.25,.5,.75,.9,1]),3))
    print('bias/norm quantiles',np.round(np.quantile(b/n,[0,.1,.25,.5,.75,.9,1]),3))
    print('nearest positive cosine',np.round(np.quantile(cor.max(axis=1),[0,.25,.5,.75,1]),3))
    print('separable rank1/rank2 energy',sum(r1)/np.sum(a*a),sum(r2)/np.sum(a*a))
    print('spatial energy\n',np.round(spatial,3))
    print('spatial DC energy fraction',np.sum(dc*dc)/(a.shape[2]*a.shape[3]*np.sum(a*a)))
print('\nFC1 row-sum / row-norm quantiles',
      np.quantile(W['fc1_w'].sum(axis=1)/np.linalg.norm(W['fc1_w'],axis=1),[0,.1,.25,.5,.75,.9,1]))
print('FC1 bias',np.round(W['fc1_b'],3))
print('FC2 col norms',np.round(np.linalg.norm(W['fc2_w']-W['fc2_w'].mean(axis=0),axis=0),3))
