# WHY: Compute the specified normalized errors and sequence-level confidence bounds from saved EXECUTE outputs only.
import numpy as np
from scipy.stats import norm
src={p:np.concatenate([np.load(f'/work/pass_{j}.npz')[p+'__outputs'] for j in range(2,10)],axis=0) for p in ['A','B']}
pred=np.concatenate([np.load(f'/work/pass_{j}.npz')['answer__outputs'] for j in range(10,14)],axis=0)
print('Independent holdout sequences',len(pred))
summ={}
for p,sl in [('A',slice(0,4)),('B',slice(4,8))]:
    for kind,start in [('E',0),('F',192)]:
        y=src[p][:,start:]
        yh=pred[:,start:,sl]
        center=y.mean(axis=(0,1),keepdims=True)
        n=np.sum((yh-y)**2,axis=(1,2))
        d=np.sum((y-center)**2,axis=(1,2))
        ratio=n.mean()/d.mean()
        se=np.std(n-ratio*d,ddof=1)/np.sqrt(len(n))/d.mean()
        low=np.sqrt(max(0.,ratio-norm.ppf(.975)*se))
        up=np.sqrt(max(0.,ratio+norm.ppf(.975)*se))
        val=np.sqrt(ratio)
        print(f'{kind}_{p}: {val:.8f}; 95% interval [{low:.8f}, {up:.8f}]; gate passed: {up<=.05}')
        summ[kind+'_'+p]=np.array([val,low,up])
net=np.load('/work/answer.npz')
print('Schema:',[(k,net[k].shape,str(net[k].dtype)) for k in net.files])
print('Parameter count',sum(net[k].size for k in net.files),
      'all finite',all(np.isfinite(net[k]).all() for k in net.files),
      'max magnitude',max(np.max(abs(net[k])) for k in net.files))
np.savez('/work/validation_summary.npz',**summ)
