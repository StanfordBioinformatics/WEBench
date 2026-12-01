# WHY: Estimate coherent first-layer drift from weight statistics and inspect output-weight quantiles; no inputs or activations are used.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/source_head.npz"); A=d["A"]; a=d["a"]; B=d["B"]; b=d["b"]
r=A.mean(1); sd=A.std(1)
cat=B[[0,4,7]].mean(0)-B[1]
dog=B[[5,6,11]].mean(0)-B[9]
e=cat+dog
alive=np.clip((sd-.052)/.010,0,1)
print("active count",sum(alive>.8),"low-activity count",sum(alive<.2))
print("fc2 quantiles all: class, 5%,25%,50%,75%,95%,max")
for j in range(12):
    print(j,np.round(np.quantile(B[j],[.05,.25,.5,.75,.95,1]),5))
print("fc2 quantiles active:")
for j in range(12):
    print(j,np.round(np.quantile(B[j,alive>.8],[.05,.25,.5,.75,.95,1]),5))
for lo,hi in [(0,.054),(.054,.058),(.058,.062),(.062,.066),(.066,.08)]:
    keep=(sd>=lo)&(sd<hi)
    print("std interval",lo,hi,"n",sum(keep),"mean of r,e,a",r[keep].mean(),e[keep].mean(),a[keep].mean())
# Fit a small statistical model to the weights. r = healthy baseline - coherent fault shift.
# Baseline distinguishes low-training-signal units from active ones.
X=np.c_[np.ones(128),1-alive,sd-sd.mean(),a-a.mean(),B.std(0)-B.std(0).mean()]
def model(p):
    base=X@p[:5]
    shift=p[5]*alive*np.tanh((cat+p[6]*dog+p[7])/p[8])
    return base-shift
lo=[-.04,-.08,-3,-.3,-2,0,.2,-.15,.005]
hi=[.04,.02,3,.3,2,.06,3,.2,.4]
p0=[.002,-.02,0,.02,0,.02,1,.06,.1]
fit=least_squares(lambda p:model(p)-r,p0,bounds=(lo,hi),max_nfev=3000)
print("nonlinear model parameters [baseline(5),amplitude,dog_weight,error_offset,softness]",fit.x)
print("resid std",np.std(model(fit.x)-r),"rstd",r.std())
# Nested linear models show robustness of the relabelling-related component.
for cols in [X[:,:2],X[:,:3],X[:,:4],X]:
    Z=np.c_[cols,alive*cat,alive*dog]
    c=np.linalg.lstsq(Z,r,rcond=None)[0]
    print("linear",Z.shape[1],"coef",np.round(c,5),"resid std",np.std(Z@c-r))
np.savez("/work/statistical_drift.npz",alive=alive,parameters=fit.x,baseline=X@fit.x[:5],
         drift=fit.x[5]*alive*np.tanh((cat+fit.x[6]*dog+fit.x[7])/fit.x[8]))
