# WHY: Estimate a midpoint transfer field from weight distributions and assess its stability using only head-weight regressions.
import numpy as np
from scipy.special import expit
from scipy.optimize import least_squares
A=W['fc1_w']; B=W['fc2_w']; a=W['fc1_b']
src=np.array([0,4,5,8,9,11]); dst=np.array([3,10]); ref=np.array([1,2,6,7])
quant=[.5,.75,.9]
loc=np.quantile(B,quant,axis=1).mean(0)
delta=np.zeros(12)
delta[src]=loc[ref].mean()-loc[src].mean()
delta[dst]=loc[ref].mean()-loc[dst].mean()
B0=B+delta[:,None]; Bmid=B+.5*delta[:,None]
print('output location corrections',np.round(delta,7))
m=A.mean(1); Ac=A-m[:,None]
C=np.c_[np.ones(128),B0.mean(0),
        np.linalg.norm(B0-B0.mean(0),axis=0),np.linalg.norm(Ac,axis=1)]
pairs=[(0,3),(5,3),(8,3),(4,10),(9,10),(11,10)]
Bm=Bmid-Bmid.mean(0)
models={}
for scale in [.025,.04,.06,.08,.12,.2,1]:
    t=sum(expit(Bm[s]/scale)*(Bmid[d]-Bmid[s]) for s,d in pairs)
    for sat in [0,.2,.4]:
        v=t if sat==0 else sat*np.tanh(t/sat)
        X=np.c_[C,v]
        c=np.linalg.lstsq(X,m,rcond=None)[0]
        resid=m-X@c
        h=np.einsum('ij,ji->i',X,np.linalg.pinv(X))
        u=v*c[-1]
        if sat==0 or scale==.06:
            print('scale/saturation',scale,sat,'coef',round(c[-1],5),
                  'LOO',round(np.sqrt(np.mean((resid/(1-h))**2)),6),
                  'mean/std/min/max',np.round([u.mean(),u.std(),u.min(),u.max()],6))
        models[str((scale,sat))]=(np.sqrt(np.mean((resid/(1-h))**2)),c[-1],u)
scale=.06
t=sum(expit(Bm[s]/scale)*(Bmid[d]-Bmid[s]) for s,d in pairs)
X=np.c_[C,t]
c=np.linalg.lstsq(X,m,rcond=None)[0]
print('chosen-reference OLS coefficients',c)
for fs in [.006,.01,.02,1]:
    cc=least_squares(lambda z:X@z-m,c,loss='soft_l1',f_scale=fs).x
    print('robust scale',fs,'transfer coeff',cc[-1])
r=m-X@c
cov=np.linalg.inv(X.T@X)*(r@r/(128-X.shape[1]))
print('transfer coefficient standard error',np.sqrt(cov[-1,-1]))
cb=np.linalg.lstsq(X,a,rcond=None)[0]
print('same model for fc1 bias: coefficient',cb[-1],'residual std',np.std(a-X@cb))
print('repaired fc1 row means quantiles',
      np.quantile(m-c[-1]*t,[0,.1,.25,.5,.75,.9,1]))
np.savez('/work/midpoint_model.npz',delta=delta,B0=B0,Bmid=Bmid,t=t,coef=c,C=C)
