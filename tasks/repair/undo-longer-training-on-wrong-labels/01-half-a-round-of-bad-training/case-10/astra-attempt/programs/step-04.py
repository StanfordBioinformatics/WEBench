# WHY: Compare weight-only estimates of common drift and class mixing, including uncertainty from resampling weight coordinates.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/source_head.npz"); A=d["A"]; a=d["a"]; B=d["B"]; b=d["b"]
sd=A.std(1); r=A.mean(1); alive=np.clip((sd-.052)/.010,0,1)
cs=B[[0,4,7]].mean(0); ds=B[[5,6,11]].mean(0)
Z0=np.c_[np.ones(128),1-alive,sd-sd.mean(),a-a.mean(),B.std(0)-B.std(0).mean()]
Z1=alive[:,None]*np.c_[cs,B[1],ds,B[9]]
rng=np.random.default_rng(23)
for nbase in [2,3,4,5]:
    Z=np.c_[Z0[:,:nbase],Z1]
    fit=np.linalg.lstsq(Z,r,rcond=None)[0]
    c=fit[-4:]
    boots=[]
    for it in range(1000):
        ix=rng.integers(0,128,128)
        cb=np.linalg.lstsq(Z[ix],r[ix],rcond=None)[0][-4:]
        boots.append(cb)
    boots=np.array(boots)
    print("nbase",nbase,"coefs",np.round(fit,5),"rmse",np.sqrt(np.mean((Z@fit-r)**2)))
    print("error source/target ratios",-c[0]/c[1],-c[2]/c[3])
    print("coef uncertainty",np.round(np.quantile(boots,[.16,.5,.84],axis=0),5))
# Fit the saturating form with source/target ratios free, regularized weakly toward no mixing.
def pred(p):
    er=p[6]*cs-B[1]+p[7]*(p[8]*ds-B[9])+p[9]
    return Z0@p[:5]-alive*p[5]*np.tanh(er/p[10])
p0=[.004,-.02,-.2,.02,.2,.02,1.2,1.2,1.2,.10,.15]
fit=least_squares(lambda p: np.r_[pred(p)-r,.004*(p[6]-1),.004*(p[8]-1)],
                  p0,bounds=([-.04,-.08,-3,-.3,-2,0,.5,.2,.5,-.2,.02],
                             [.04,.02,3,.3,2,.06,2.5,3,2.5,.3,.5]),
                  max_nfev=3000)
print("nonlinear free ratios:",fit.x)
print("rmse",np.sqrt(np.mean((pred(fit.x)-r)**2)))
print("implied class mixing",(fit.x[6]-1)/4,(fit.x[8]-1)/4)
# Weight products only: compare output-row alignments to incoming row means and biases.
print("B @ r:",np.round(B@r,5))
print("B @ a:",np.round(B@a,5))
print("source-mean and target correlations:\n",np.round(np.corrcoef(np.array([cs,B[1],ds,B[9],r,sd])),4))
np.savez("/work/mixing_fit.npz",parameters=fit.x)
