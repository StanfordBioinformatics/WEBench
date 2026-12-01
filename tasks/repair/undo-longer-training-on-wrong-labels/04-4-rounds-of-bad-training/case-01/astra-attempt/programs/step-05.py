# WHY: Estimate output-weight location shifts and first-layer merger-aligned drift from weight statistics alone.
import numpy as np
from scipy import stats
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']; B=d['B']; b=d['b']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
ref=[3,4,8,9]; gone=[1,2,5,6,7,10]; recv=[0,11]
quantiles=np.array([.65,.7,.75,.8,.85,.9,.95])
Q=np.quantile(B,quantiles,axis=1).T
target=Q[ref].mean(0)
print('reference upper-quantile locations',target)
print('reference shifts by quantile, removed rows')
print(target-Q[gone])
print('mean upper-quantile shifts',np.mean(target-Q,axis=1))
print('median upper-quantile shifts',np.median(target-Q,axis=1))
print('unaffected mean/std regression',stats.linregress(B[ref].std(1), B[ref].mean(1)))
# A preliminary weight-distribution reconstruction, used only for weight algebra.
C=B.copy()
shift=np.mean(target-Q,axis=1)
for j in gone: C[j]+=shift[j]
for j,peers in [(0,[5,7,10]),(11,[1,2,6])]:
    s=np.mean(B[peers].std(1))/B[j].std()
    # Align the upper quantiles after restoring recipient-row spread.
    off=np.mean(target-s*Q[j])
    C[j]=s*B[j]+off
    print('recipient scale, offset',j,s,off)
print('preliminary C row means/stds')
print(np.column_stack([C.mean(1),C.std(1)]))
r=A.mean(1)
T=np.array([3*C[0]-C[[5,7,10]].sum(0),3*C[11]-C[[1,2,6]].sum(0)]).T
T-=T.mean(0)
control=np.column_stack([np.ones(128),C.mean(0),np.linalg.norm(C,axis=0),np.max(C,axis=0)])
for name,X in [('linear contrast',T),('saturated contrast',np.tanh(T/.25))]:
    full=np.column_stack([control,X])
    coef=np.linalg.lstsq(full,r,rcond=None)[0]
    print(name,'r coefficients',coef,'residual std',np.std(r-full@coef),'drift std',np.std(X@coef[-2:]))
    cb=np.linalg.lstsq(full,a,rcond=None)[0]
    print(name,'bias coefficients',cb,'residual std',np.std(a-full@cb))
# Affinity-weighted initial-gradient signatures: weight transformations, not evaluations on features.
for scale in [.05,.1,.2]:
    F=1/(1+np.exp(-C/scale))
    T2=[]
    for dst,src in [(0,[5,7,10]),(11,[1,2,6])]:
        diff=(C[dst]-C[src])*F[src]
        t=diff.sum(0)
        T2.append(t-t.mean())
    T2=np.array(T2).T
    full=np.column_stack([control,T2])
    coef=np.linalg.lstsq(full,r,rcond=None)[0]
    print('affinity',scale,'coefficients',coef,'resid',np.std(r-full@coef),'drift',np.std(T2@coef[-2:]))
np.savez('/work/weight_stats.npz',C=C,shift=shift,quantiles=quantiles,target=target)
