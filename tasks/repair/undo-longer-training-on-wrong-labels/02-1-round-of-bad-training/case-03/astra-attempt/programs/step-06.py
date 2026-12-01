# WHY: Compare bounded Adam-like drift models against weight statistics only, with held-out weight rows for a complexity check.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_weights.npz")
A,b,B,c=(D[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b"))
groups=[([0,5,8],3),([4,9,11],10)]
Bc=B.copy()
for src,t in groups:
    eta=(B[t].mean()-B[src].mean())/2
    Bc[src]+=eta; Bc[t]-=eta
v=sum(3*Bc[t]-Bc[src].sum(0) for src,t in groups)
q=sum(np.sum((Bc[t][None,:]-Bc[src])*Bc[src],0) for src,t in groups)
E=((Bc-Bc.mean(0))**2).sum(0)
N=((A-A.mean(1,keepdims=True))**2).sum(1)
m=A.mean(1)
X0=np.column_stack([np.ones(128),E-E.mean(),N-N.mean()])
R=np.column_stack([v,q])
def fit(ids, cap):
    X=X0[ids]; Y=m[ids]; F=R[ids]
    initial=np.linalg.lstsq(np.column_stack([X,F]),Y,rcond=None)[0]
    if cap is None:
        return initial
    def fun(p):
        return X@p[:3]+cap*np.tanh(F@p[3:]/cap)-Y
    return least_squares(fun, initial, max_nfev=300).x
def predict(ids,p,cap):
    delta=R[ids]@p[3:]
    if cap is not None: delta=cap*np.tanh(delta/cap)
    return X0[ids]@p[:3]+delta
rng=np.random.default_rng(729)
folds=np.array_split(rng.permutation(128),8)
for cap in [None,.02,.025,.03,.04,.06]:
    p=fit(np.arange(128),cap)
    drift=R@p[3:]
    if cap is not None: drift=cap*np.tanh(drift/cap)
    cv=np.zeros(128)
    for ids in folds:
        train=np.setdiff1d(np.arange(128),ids)
        pp=fit(train,cap); cv[ids]=predict(ids,pp,cap)
    print("cap",cap,"coef",p,"resid rms",np.sqrt(np.mean((predict(np.arange(128),p,cap)-m)**2)),
          "weight-row CV RMS",np.sqrt(np.mean((cv-m)**2)))
    print("drift range/mean/std:",drift.min(),drift.max(),drift.mean(),drift.std())
# Bootstrap stability of the parsimonious linear model.
coefs=[]
for _ in range(1000):
    ids=rng.integers(0,128,128)
    coefs.append(fit(ids,None))
coefs=np.array(coefs)
print("Linear coefficient 5/50/95 percentiles\n",np.quantile(coefs,[.05,.5,.95],axis=0))
