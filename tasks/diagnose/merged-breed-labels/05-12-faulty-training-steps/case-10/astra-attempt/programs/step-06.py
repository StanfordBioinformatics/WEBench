# WHY: Compare nonlinear, weight-derived fine-tuning signatures while controlling for pre-existing linear weight alignments.
import numpy as np,itertools
z=np.load('/work/head.npz'); A,F=z['A'],z['F']
groups=[[0,3,6,7],[1,2,5,11],[4,8,9,10]]
choices=[c for c in itertools.product(*[[-1]+g for g in groups]) if c!=(-1,-1,-1)]
r=F.mean(1)
X=np.column_stack([np.ones(128),A.T])
P=np.eye(128)-X@np.linalg.pinv(X)
rr=P@r
print('r std, residual std',r.std(),rr.std())
results=[]
for beta in [0,5,10,20,40]:
    contrast={}
    for gi,g in enumerate(groups):
        wt=np.exp(beta*(A[g]-A[g].mean(0)))
        wt/=wt.mean(0)
        for c in g: contrast[(gi,c)]=np.sum(wt*(A[c]-A[g]),axis=0)
    for nonlinear in ['linear','.5','1','2','4','sign']:
        scores=[]
        for c in choices:
            q=sum((contrast[(gi,cc)] for gi,cc in enumerate(c) if cc>=0),start=np.zeros(128))
            q=q/(q.std()+1e-8)
            if nonlinear=='sign': q=np.sign(q)
            elif nonlinear!='linear': q=np.tanh(float(nonlinear)*q)
            qp=P@q
            co=float(rr@qp/(np.linalg.norm(rr)*np.linalg.norm(qp)+1e-12))
            scores.append((co,c))
            results.append((co,beta,nonlinear,c))
        print('beta',beta,'function',nonlinear,':',sorted(scores,reverse=True)[:4])
print('Overall top',sorted(results,reverse=True)[:20])
print('Residual-head correlation by fc2 row moments:')
from scipy.stats import skew
print('row skew',skew(A,axis=1))
print('positive mean',np.array([a[a>0].mean() for a in A]))
print('frac pos',(A>0).mean(1))
print('negative mean',np.array([a[a<0].mean() for a in A]))
