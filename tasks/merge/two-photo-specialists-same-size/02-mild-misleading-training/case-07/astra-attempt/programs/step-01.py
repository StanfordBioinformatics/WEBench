# WHY: Inspect only supplied weights to identify shared structure and specialist-specific capacity.
import numpy as np
print(type(W))
print(list(W.keys()))
for p in ['base','A','B']:
    for n in ['conv6_w','conv6_b','fc1_w','fc1_b','fc2_w','fc2_b']:
        a=np.asarray(W[p+'_'+n])
        print(p,n,a.shape,'norm',float(np.linalg.norm(a)),'min/max',float(a.min()),float(a.max()))
for n in ['conv6_w','conv6_b','fc1_w','fc1_b']:
    a,b,c=[np.asarray(W[p+'_'+n]) for p in ['base','A','B']]
    print('diff',n,'A-base',np.linalg.norm(b-a),'B-base',np.linalg.norm(c-a),'A-B',np.linalg.norm(b-c))
for p in ['base','A','B']:
    for n in ['conv6_w','fc1_w','fc2_w']:
        a=np.asarray(W[p+'_'+n]).reshape(W[p+'_'+n].shape[0],-1)
        r=np.linalg.norm(a,axis=1)
        print(p,n,'row norm quantiles',np.quantile(r,[0,.05,.25,.5,.75,.95,1]))
        if n!='fc2_w':
            print('smallest rows',np.argsort(r)[:20].tolist())
            print('sv',np.linalg.svd(a,compute_uv=False)[::8])
