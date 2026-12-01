# WHY: Measure weight-only channel redundancy, spatial separability, and head structure.
import numpy as np
z=np.load('/work/source_weights.npz')
for l in range(1,7):
    w=z[f'conv{l}_w']; b=z[f'conv{l}_b']
    flat=w.reshape(len(w),-1)
    fn=np.linalg.norm(flat,axis=1)
    cos=flat@flat.T/np.outer(fn,fn); np.fill_diagonal(cos,-1)
    ratios=[]; dc=[]; sig=[]
    for i in range(w.shape[1]):
        a=w[:,i].reshape(w.shape[0],-1)
        u,s,v=np.linalg.svd(a,full_matrices=False)
        ratios.append(s[0]**2/(s@s))
        dc.append(np.linalg.norm(a.sum(1))**2/(a.shape[1]*np.sum(a*a)))
        sig.append(s[:3])
    print('conv',l,'nearest positive cosine quantiles',
          np.round(np.quantile(cos.max(1),[0,.25,.5,.75,1]),3))
    print('  separable energy',np.round(np.quantile(ratios,[0,.25,.5,.75,1]),3),
          'DC energy',np.round(np.quantile(dc,[0,.25,.5,.75,1]),3))
    print('  spatial mean abs',np.round(np.mean(np.abs(w),axis=(0,1)),4))
    print('  spatial signed mean',np.round(np.mean(w,axis=(0,1)),4))
    print('  bias',np.round(b,2))
f=z['fc1_w']; b=z['fc1_b']; c=z['fc2_w']
print('fc1 sums',np.round(f.sum(1),2))
print('fc1 bias',np.round(b,2))
print('fc2 class row sums',np.round(c.sum(1),2))
print('fc1 positive weight energy fraction',
      np.round(np.quantile(np.sum(np.maximum(f,0)**2,axis=1)/np.sum(f*f,axis=1),[0,.1,.25,.5,.75,.9,1]),3))
print('fc1 singular spectrum',np.round(np.linalg.svd(f,compute_uv=False)[:24],3))
print('attn q',np.round(z['attn_q'],3))
