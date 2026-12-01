# WHY: Summarize already-returned activations to diagnose the mechanism; no network is evaluated and no weights are fitted.
import numpy as np
r=np.load('/work/pass_1.npz')
print(r.files)
for p in ['A','B']:
    print('\n',p)
    for name in ['conv5','conv6','pooled','fc1']:
        a=r[p+'__'+name]
        dims=(0,2,3) if a.ndim==4 else (0,)
        mu=a.mean(dims); mx=a.max(dims); mn=a.min(dims); pos=(a>0).mean(dims)
        print(name,'global mean/max',a.mean(),a.max(),'zero channels',sum(mx==0),'always positive',sum(mn>0))
        print('channel means quantiles',np.quantile(mu,[0,.1,.25,.5,.75,.9,1]))
        print('positive fractions quantiles',np.quantile(pos,[0,.1,.25,.5,.75,.9,1]))
        if name in ['conv6','fc1']:
            print('index mean min max fractionpositive')
            for i in range(128):
                print(i, *(round(float(q),4) for q in [mu[i],mn[i],mx[i],pos[i]]))
    print('outputs',np.round(r[p+'__outputs'],3))
