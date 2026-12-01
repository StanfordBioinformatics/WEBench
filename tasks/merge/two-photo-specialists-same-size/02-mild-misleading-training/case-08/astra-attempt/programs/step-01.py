# WHY: Inspect only weight shapes, norms, changes, and row similarities to identify a weight-based merge mechanism.
import numpy as np
print(type(W))
print(list(W.keys()))
for layer in ['conv6_w','conv6_b','fc1_w','fc1_b','fc2_w','fc2_b']:
    print('\n',layer)
    for p in ['base','A','B']:
        a=np.asarray(W[p+'_'+layer])
        print(p, a.shape, 'norm',np.linalg.norm(a), 'min/max',a.min(),a.max(),
              'zeros', np.mean(a==0))
    if layer not in ['fc2_w','fc2_b']:
        base=W['base_'+layer]; a=W['A_'+layer]; b=W['B_'+layer]
        print('delta norms A,B,AB',np.linalg.norm(a-base),np.linalg.norm(b-base),np.linalg.norm(a-b))
for p in ['base','A','B']:
    for name in ['conv6_w','fc1_w']:
        x=np.asarray(W[p+'_'+name]).reshape(128,-1)
        n=np.linalg.norm(x,axis=1)
        s=np.linalg.svd(x,compute_uv=False)
        sim=x@x.T / np.outer(n,n)
        np.fill_diagonal(sim,-np.inf)
        print(p,name,'row norm quantiles',np.quantile(n,[0,.1,.25,.5,.75,.9,1]),
              'top cos quantiles',np.quantile(np.max(sim,axis=1),[0,.25,.5,.75,1]),
              'singulars',s[::8])
