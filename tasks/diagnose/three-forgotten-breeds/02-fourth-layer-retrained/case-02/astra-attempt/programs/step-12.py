# WHY: Compare folded weight/bias tensor relationships, including geometric padding factors.
import numpy as np
w=np.load('/work/source_weights.npz')
D=np.load('/work/maps.npz')['D4']
D/=np.linalg.norm(D,axis=1,keepdims=True)
for i,side,dil in [(2,32,1),(3,16,2),(4,8,1),(5,8,1),(6,8,1)]:
    k=w[f'conv{i}_w']; b=w[f'conv{i}_b']
    kh,kw=k.shape[-2:]
    p=(1-np.abs((np.arange(kh)-kh//2)*dil)/side)[:,None]*(1-np.abs((np.arange(kw)-kw//2)*dil)/side)[None,:]
    C=(k*p).sum((2,3))
    s=C.sum(1)
    X=np.stack([np.ones_like(s),s],1)
    coef=np.linalg.lstsq(X,b,rcond=None)[0]
    resid=b-X@coef
    print('conv',i,'intercept,slope',np.round(coef,4),'resid rms',round(np.sqrt(np.mean(resid**2)),4))
    if i==4:
        print('conv4 centered bias class projections',np.round(D@resid,3))
        print('lowest',np.argsort(D@resid)[:7])
        for g in range(4):
            ss=s[24*g:24*g+24]; bb=b[24*g:24*g+24]
            gg=np.stack([np.ones(24),ss],1)
            rr=bb-gg@np.linalg.lstsq(gg,bb,rcond=None)[0]
            print('group',g,'class residuals',np.round(D[:,24*g:24*g+24]@rr,3))
