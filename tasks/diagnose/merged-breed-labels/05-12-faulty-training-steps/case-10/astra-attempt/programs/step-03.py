# WHY: Test a weight-only gradient-direction signature for each permitted relabelling; no network is run.
import numpy as np,itertools
z=np.load('/work/head.npz')
A,b,F,d=[z[k] for k in ['A','b','F','d']]
groups=[[0,3,6,7],[1,2,5,11],[4,8,9,10]]
r=F.mean(1)
centered=lambda x:x-x.mean()
corr=lambda x,y:float(centered(x)@centered(y)/(np.linalg.norm(centered(x))*np.linalg.norm(centered(y))))
scores=[]
for choices in itertools.product(*[[-1]+g for g in groups]):
    if choices==(-1,-1,-1): continue
    q=sum((4*A[c]-A[g].sum(0) for c,g in zip(choices,groups) if c>=0),start=np.zeros(128))
    scores.append((corr(r,q),corr(r,np.tanh(q/.1)),choices))
print('fc1 row mean correlations: linear, saturating, (group A,B,C; -1=healthy)')
for s in sorted(scores,reverse=True)[:25]: print(s)
print('Individual destination contrasts')
for g in groups:
    for c in g:
        q=4*A[c]-A[g].sum(0)
        print(c, 'linear',round(corr(r,q),4),'sign',round(corr(r,np.sign(q)),4))
print('Correlations for alternative fc1 row location statistics')
for name,v in [('mean',r),('median',np.median(F,axis=1)),('trimmean',np.sort(F,axis=1)[:,16:-16].mean(1)),('midquart',np.quantile(F,.75,axis=1)+np.quantile(F,.25,axis=1))]:
    top=[]
    for choices in itertools.product(*[[-1]+g for g in groups]):
        if choices==(-1,-1,-1): continue
        q=sum((4*A[c]-A[g].sum(0) for c,g in zip(choices,groups) if c>=0),start=np.zeros(128))
        top.append((corr(v,q),choices))
    print(name,sorted(top,reverse=True)[:10])
print('fc1 rowmeans:',r)
