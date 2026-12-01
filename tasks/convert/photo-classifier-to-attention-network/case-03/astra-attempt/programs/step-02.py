# WHY: Analyze channel-summed weight maps and bias relations, without evaluating any input.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/source_weights.npz')
K={}
for i in range(1,7):
    a=w[f'conv{i}_w'].sum(axis=(2,3))
    if i==4:
        t=np.zeros((96,96))
        for j in range(4): t[24*j:24*(j+1),24*j:24*(j+1)]=a[24*j:24*(j+1)]
        a=t
    K[i]=a
    b=w[f'conv{i}_b']
    rs=a.sum(1)
    c=-rs@b/(rs@rs)
    s=np.linalg.svd(a,compute_uv=False)
    print('layer',i,'constant bias-cancelling coefficient',round(c,4),
          'residual rms',round(float(np.std(b+rs*c)),4),
          'row norm median',round(float(np.median(np.linalg.norm(a,axis=1))),3),
          'sv',np.round(s[:12],3))
    if i>=2:
        ridge=1.
        mu=lsq_linear(np.vstack([a,ridge*np.eye(a.shape[1])]),
                      np.r_[-b,ridge*np.full(a.shape[1],max(.15,c))],
                      bounds=(.05,2.)).x
        print('  regularized positive bias relation: min/mean/max',
              np.round([mu.min(),mu.mean(),mu.max()],3))
for name in ['fc1_w','fc2_w']:
    a=w[name]
    s=np.linalg.svd(a,compute_uv=False)
    print(name,'singular values',np.round(s[:24],3))
a=w['conv1_w'].reshape(32,-1)
c=a@a.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1))
print('conv1 most opposite cosines:',np.round(np.sort(c,axis=1)[:,0],2))
np.savez('/work/channel_maps.npz',**{f'K{i}':a for i,a in K.items()})
