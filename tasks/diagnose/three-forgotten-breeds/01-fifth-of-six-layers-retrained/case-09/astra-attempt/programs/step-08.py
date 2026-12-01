# WHY: Compare sparse explanations and channel-bootstrap stability using only padded weight/bias residuals.
import numpy as np,itertools
from scipy.optimize import nnls
w=np.load('/work/weights.npz')
F=w['fc2_w']; F-=F.mean(0)
H=w['fc1_w']; p=np.array([5,6,7,8,7,6,5])/8
S6=w['conv6_w'][:,:,:,0]@p
s=(w['conv5_w'][:,:,0,:]@p).sum(1); b=w['conv5_b']
sets=np.array(list(itertools.combinations(range(16),3)))
P=lambda a:np.maximum(a,0)
saved={}
for fg,cg,dg in [(0,0,0),(1,0,0),(0,0,1),(1,0,1),(0,1,1),(1,1,1)]:
    c=(P(F) if fg else F)@H
    d=(P(c) if cg else c)@S6
    if dg:d=P(d)
    d/=np.sqrt(np.mean(d*d,axis=0))[None,:]+.1*np.sqrt(np.mean(d*d))
    d-=d.mean(1,keepdims=True)
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    key=f'{fg}{cg}{dg}';saved[key]=d
    for m in [.4,.6,.8]:
        r=b+m*s; r-=r.mean()
        arr=[]
        for ids in sets:
            x,err=nnls(d[ids].T,-r)
            arr.append((err,tuple(ids),x))
        arr.sort(key=lambda v:v[0])
        print(key,'scale',m,'top',[(round(e,3),ss,np.round(x,2).tolist()) for e,ss,x in arr[:4]])
# Bootstrap the individual projection rankings; no behavior is sampled or fitted.
rng=np.random.default_rng(8411)
r=b+.6*s
for key,d in saved.items():
    dc=d-d.mean(0)
    dc/=np.linalg.norm(dc,axis=1,keepdims=True)
    rr=r-np.median(r)
    for clipping in [False,True]:
        rv=np.tanh(rr) if clipping else rr
        ix=rng.integers(0,128,(2000,128))
        sc=(dc[:,ix]*rv[ix][None,:,:]).sum(2).T
        counts=np.bincount(np.argsort(sc,axis=1)[:,:3].ravel(),minlength=16)/2000
        print('bootstrap',key,'clip',clipping,np.round(counts,3))
np.savez('/work/padded_directions.npz',**saved)
