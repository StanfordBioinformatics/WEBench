# WHY: Fit a low-dimensional statistical model of head-weight drift, with nonnegative inverse updates for missing-label rows.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]
S=np.array([0,4,5,6,7,11]); T=np.array([1,9]); N=np.array([2,3,8,10])
am=A.mean(1); an=np.linalg.norm(A,axis=1)
# Strata are defined exclusively by incoming weights.
strata=[np.arange(128)]
for s in (am,an):
    strata.extend(np.array_split(np.argsort(s),4))
qs=np.array([.1,.25,.5,.75,.9])
targets=[np.quantile(B[np.ix_(N,ids)],qs) for ids in strata]
weights=np.array([2.]+[1.]*8)
# Source repair is a clipped affine function of the current outgoing coefficient
# and the hidden unit's incoming-weight statistics.
def delta_source(p):
    a,wb,wm,wn=p
    return np.clip(a+wb*B[S]+wm*am+wn*(an-.75),0,.12)
def source_residual(p):
    R=B[S]+delta_source(p)
    return np.concatenate([np.sqrt(w)*(
        np.quantile(R[:,ids],qs)-tar) for ids,tar,w in zip(strata,targets,weights)])
bounds=([0,0,0,0],[.09,.6,4,1.2])
res=least_squares(source_residual,[.03,.15,.7,.15],bounds=bounds,
                  diff_step=1e-4,max_nfev=1500)
print("source [constant, own-weight, Amean, Anorm] fit",res.x)
print("source distribution residual rms",np.sqrt(np.mean(res.fun**2)))
print("source delta quantiles",np.quantile(delta_source(res.x),[0,.1,.25,.5,.75,.9,1]))
print("source row mean delta",delta_source(res.x).mean(1))
# Target repair: reverse an offset and contraction, optionally reverse borrowing
# from the three source rows. This is still an objective on weight distributions.
Sgroup=np.stack([B[[0,4,7]].mean(0),B[[5,6,11]].mean(0)])
def delta_target(p):
    a,wb,wm,wn,mix=p
    return a+wb*B[T]+wm*am+wn*(an-.75)-mix*Sgroup
def target_residual(p):
    R=B[T]+delta_target(p)
    return np.concatenate([np.sqrt(w)*(
        np.quantile(R[:,ids],qs)-tar) for ids,tar,w in zip(strata,targets,weights)])
tr=least_squares(target_residual,[-.02,.15,-.5,0,.1],
                 bounds=([-.08,0,-4,-1.2,0],[.04,.8,1,1.2,.5]),
                 diff_step=1e-4,max_nfev=1500)
print("target [constant, own-weight, Amean, Anorm, source mixing] fit",tr.x)
print("target distribution residual rms",np.sqrt(np.mean(tr.fun**2)))
print("target delta quantiles",np.quantile(delta_target(tr.x),[0,.1,.25,.5,.75,.9,1]))
print("target row mean delta",delta_target(tr.x).mean(1))
R=B.copy(); R[S]+=delta_source(res.x); R[T]+=delta_target(tr.x)
print("repaired row mean/std/q90",np.column_stack([R.mean(1),R.std(1),np.quantile(R,.9,axis=1)]))
D=np.column_stack([B[1]-B[[0,4,7]].mean(0),B[9]-B[[5,6,11]].mean(0)])
DR=np.column_stack([R[1]-R[[0,4,7]].mean(0),R[9]-R[[5,6,11]].mean(0)])
print("raw and restored contrasts' mean/std",D.mean(0),D.std(0),DR.mean(0),DR.std(0))
print("corr Amean with restored contrasts",np.corrcoef(np.column_stack([am,DR]).T))
print("Amean regression on restored contrasts",np.linalg.lstsq(np.column_stack([np.ones(128),DR]),am,rcond=None)[0])
np.savez("/work/weight_drift_fit.npz",source_params=res.x,target_params=tr.x,
         B_restored=R,source_delta=delta_source(res.x),target_delta=delta_target(tr.x))
