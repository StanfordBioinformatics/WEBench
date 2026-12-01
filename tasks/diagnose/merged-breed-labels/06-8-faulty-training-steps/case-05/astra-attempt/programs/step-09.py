# WHY: Check mapping alignment on weight-defined subsets, excluding nearly undeveloped hidden units.
import numpy as np
from itertools import product
W=np.load("/work/weights.npz")
A,V,b=W["fc1_w"],W["fc2_w"],W["fc1_b"]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
tslist=[t for t in product(*[[-1]+g for g in groups]) if t!=(-1,-1,-1)]
y=A.mean(1)
Z=np.c_[np.ones(128),A.std(1),V.std(0),V.max(0),V.mean(0),b]
for statname,stat in [("output-column spread",V.std(0)),("incoming-row spread",A.std(1))]:
    for fraction in [0,.1,.2,.3]:
        ix=np.flatnonzero(stat>=np.quantile(stat,fraction))
        z=Z[ix]; Q=np.linalg.qr(z)[0]
        res=lambda x:x-Q@(Q.T@x)
        yy=res(y[ix])
        for alpha in [0,.25,.5]:
            S=1+alpha*np.tanh(V/.07)
            results=[]
            for ts in tslist:
                d=sum((np.sum((V[t]-V[g])*S[g],axis=0) for g,t in zip(groups,ts) if t>=0),start=np.zeros(128))
                u=res(np.sign(d[ix]))
                corr=yy@u/np.linalg.norm(yy)/np.linalg.norm(u)
                results.append((round(float(corr),5),ts))
            results.sort(reverse=True)
            print(statname,"remove",fraction,"n",len(ix),"selectivity",alpha,results[:3])
# Examine how widely the group-specific contrast is spread across input-weight columns.
print("\nPer-group input-column alignments:")
for g,t in zip(groups,[0,1,9]):
    d=4*V[t]-V[g].sum(0)
    other=np.c_[Z,*[(4*V[tt]-V[gg].sum(0)) for gg,tt in zip(groups,[0,1,9]) if tt!=t]]
    Q=np.linalg.qr(other)[0]
    d=d-Q@(Q.T@d)
    q=d@A/(d@d)
    print(t,"mean",q.mean(),"SD",q.std(),"positive fraction",(q>0).mean(),"quantiles",np.quantile(q,[.1,.25,.5,.75,.9]))
