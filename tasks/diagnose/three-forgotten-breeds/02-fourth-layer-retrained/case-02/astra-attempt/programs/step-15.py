# WHY: Estimate the conv4 row-sum anomaly from weight/bias regression and check class alignment robustness.
import numpy as np, itertools
w=np.load('/work/source_weights.npz'); ds=np.load('/work/directions.npz')
p=1-np.abs(np.arange(3)-1)/8
s=(w['conv4_w']*p[None,None,:,None]*p[None,None,None,:]).sum((1,2,3))
b=w['conv4_b']
one=np.ones(96)
X=np.stack([one,b],1)
coef=np.linalg.lstsq(X,s,rcond=None)[0]
mu=-1/coef[1]
r=(s-X@coef)*mu
print('row sums regressed on bias: intercept,slope',np.round(coef,4),'implied scale',round(mu,4))
print('anomaly rms',round(np.sqrt(np.mean(r*r)),4))
resids={'global':r}
G=np.repeat(np.eye(4),24,axis=0)
for name,X in [
    ('group_offsets',np.column_stack([G,b])),
    ('group_slopes',np.column_stack([G,G*b[:,None]])),
    ('norm_adjusted',np.column_stack([G,b,np.linalg.norm(w['conv4_w'].reshape(96,-1),axis=1)]))]:
    resids[name]=(s-X@np.linalg.lstsq(X,s,rcond=None)[0])*mu
T=np.array(list(itertools.combinations(range(16),3)))
for method in ['signed','classpositive','guided','guidednorm']:
    D=np.maximum(ds[method],0)
    D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    for name,r in resids.items():
        scores=D@r
        V=D[T].sum(1); V-=V.mean(1,keepdims=True)
        co=-V@r/(np.linalg.norm(V,axis=1)*np.linalg.norm(r))
        ix=np.argsort(co)[-5:][::-1]
        print(method,name,'lowest',np.argsort(scores)[:5],
              'scores',np.round(scores,3))
        print('triples',[(T[t].tolist(),round(co[t],3)) for t in ix[:3]])
np.savez('/work/conv4_anomaly.npz',scale=mu,**resids)
