# WHY: Examine conv4's bias/kernel-sum inconsistency using only parameter regressions and downstream weight projections.
import numpy as np
w={k:v.astype(float) for k,v in np.load('/work/weights.npz').items()}
ds=np.load('/work/directions.npz'); D=ds['D']; b=w['conv4_b']; s=D.sum(1)
X=np.stack([np.ones(96),s],1)
coef=np.linalg.lstsq(X,b,rcond=None)[0]
res=b-X@coef
resg=np.empty(96)
for g in range(4):
    sl=slice(24*g,24*(g+1))
    c=np.linalg.lstsq(X[sl],b[sl],rcond=None)[0]
    resg[sl]=b[sl]-X[sl]@c
    print('group',g,'intercept/slope',np.round(c,3),'residual std',resg[sl].std())
for name in ['linear','positive_head','rectified_back','positive_back']:
    A=ds[name].astype(float); A-=A.mean(0)
    R=A/np.linalg.norm(A,axis=1)[:,None]
    print('\n',name)
    print('all-ones align',np.round(R.sum(1),3))
    print('global-fit residual alignment',np.round(R@res,3),'lowest',np.argsort(R@res)[:6].tolist())
    print('group-fit residual alignment',np.round(R@resg,3),'lowest',np.argsort(R@resg)[:6].tolist())
    for mu in [.3,.5,.7]:
        r=b+mu*s
        r-=r.mean()
        print('mean-centered residual',mu,np.round(R@r,3),'lowest',np.argsort(R@r)[:6].tolist())
    e,Q=np.linalg.eigh(A@A.T)
    inv=(Q*np.where(e>e.max()*1e-8,1/np.sqrt(np.maximum(e,e.max()*1e-8)),0))@Q.T
    print('whitened fit-residual align',np.round(inv@A@res,3))
