# WHY: Compare coupled inverse-drift reconstructions using weight statistics only, not classifier behavior.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]
S=np.array([0,4,5,6,7,11]); T=np.array([1,9]); N=np.array([2,3,8,10])
D=np.column_stack([B[1]-B[[0,4,7]].mean(0),B[9]-B[[5,6,11]].mean(0)])
beta=np.linalg.lstsq(np.column_stack([np.ones(128),D]),A.mean(1),rcond=None)[0][1:]
groups=np.stack([B[[0,4,7]].mean(0),B[[5,6,11]].mean(0)])
qs=np.array([.1,.25,.5,.75,.9])
results={}
for strength in [.5,.75,1.0]:
    R=np.load("/work/weight_drift_fit.npz")["B_restored"]
    for it in range(4):
        DR=np.column_stack([R[1]-R[[0,4,7]].mean(0),R[9]-R[[5,6,11]].mean(0)])
        # Mid-trajectory output contrasts approximate the direction driving fc1.
        drift=strength*((D+DR)/2)@beta
        AA=A-drift[:,None]
        am=AA.mean(1); an=np.linalg.norm(AA,axis=1)
        strata=[np.arange(128)]
        for s in (am,an):
            strata.extend(np.array_split(np.argsort(s),4))
        targets=[np.quantile(B[np.ix_(N,ids)],qs) for ids in strata]
        ws=np.array([2.]+[1.]*8)
        def ds(p):
            return np.clip(p[0]+p[1]*B[S]+p[2]*am+p[3]*(an-.75),0,.085)
        def dt(p):
            return np.clip(p[0]+p[1]*B[T]+p[2]*am+p[3]*(an-.75)-p[4]*groups,-.085,.085)
        def loss(RR):
            return np.concatenate([np.sqrt(w)*(np.quantile(RR[:,ids],qs)-tar)
                                   for ids,tar,w in zip(strata,targets,ws)])
        sr=least_squares(lambda p:loss(B[S]+ds(p)),[.03,.15,.7,.15],
                bounds=([0,0,0,0],[.09,.5,3,.8]),diff_step=1e-4,max_nfev=1000)
        tr=least_squares(lambda p:loss(B[T]+dt(p)),[-.025,.2,-1.,0,.15],
                bounds=([-.08,0,-4,-.8,0],[.04,.6,1,.8,.5]),diff_step=1e-4,max_nfev=1000)
        R=B.copy();R[S]+=ds(sr.x);R[T]+=dt(tr.x)
    label=str(strength)
    results[label+"_A"]=AA; results[label+"_B"]=R
    results[label+"_drift"]=drift; results[label+"_source_params"]=sr.x
    results[label+"_target_params"]=tr.x
    print("\nstrength",strength)
    print("source params",sr.x,"target params",tr.x)
    print("distribution RMS",np.sqrt(np.mean(sr.fun**2)),np.sqrt(np.mean(tr.fun**2)))
    print("A mean/std of row means",am.mean(),am.std())
    print("A entry drift quantiles",np.quantile(drift,[0,.1,.5,.9,1]))
    print("B source delta avg/min/max",ds(sr.x).mean(),ds(sr.x).min(),ds(sr.x).max())
    print("B target delta avg/min/max",dt(tr.x).mean(),dt(tr.x).min(),dt(tr.x).max())
    DR=np.column_stack([R[1]-R[[0,4,7]].mean(0),R[9]-R[[5,6,11]].mean(0)])
    print("corr repaired Amean,cat,dog\n",np.corrcoef(np.column_stack([am,DR]).T))
    print("B row mean/std/q90\n",np.column_stack([R.mean(1),R.std(1),np.quantile(R,.9,axis=1)]))
np.savez("/work/coupled_weight_models.npz",**results)
