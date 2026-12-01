# WHY: Compare sparse explanations of a weight/bias discrepancy; no examples, outputs, or activations are used.
import numpy as np, itertools
from scipy.optimize import nnls
w=np.load('/work/weights.npz'); z=np.load('/work/directions.npz')
b=w['conv4_b']; s=z['K4'].sum(1)
triples=list(itertools.combinations(range(16),3))
allresults={}
for vn in ['signed','headpos','eachpos','fc2pos']:
    Q=z[vn].copy(); Q-=Q.mean(0)
    for pw in [0,.5,1]:
        scale=np.sqrt((Q*Q).mean(0))
        D=Q/(scale[None,:]**pw+1e-9)
        D-=D.mean(1,keepdims=True)
        D/=np.linalg.norm(D,axis=1,keepdims=True)
        for mu in [.45,.6,.75]:
            r=b+mu*s; r-=r.mean()
            res=[]
            for t in triples:
                X=-D[list(t)].T
                coef,err=nnls(X,r)
                res.append((err*err,t,coef))
            res.sort(key=lambda q:q[0])
            print(vn,'channel power',pw,'mu',mu,'r2',round(float(r@r),2),
                  'best',[(t,round(e,2),np.round(c,1).tolist()) for e,t,c in res[:4]])
            allresults[f'{vn}_{pw}_{mu}']=np.array([next(e for e,tt,c in res if tt==t) for t in triples])
np.savez('/work/sparse_scores.npz',triples=np.array(triples),**allresults)
