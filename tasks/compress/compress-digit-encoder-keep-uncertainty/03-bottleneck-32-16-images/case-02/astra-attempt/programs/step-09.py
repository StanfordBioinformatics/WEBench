# WHY: Analyze recorded outputs only; do not evaluate any network or modify candidate weights.
import numpy as np
for p in [1,2,3,4]:
    f=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",f.files)
def get(p,suffix):
    f=np.load(f"/work/pass_{p}.npz")
    return f[[k for k in f.files if k.endswith("__"+suffix)][0]]
for name, ps, pt, inputfile in [("calibration",1,3,"/work/calibration.npy"),("stress",2,4,"/work/stress.npy")]:
    t,u=get(ps,"outputs"),get(pt,"outputs")
    mu,l=t[:,:8],t[:,8:]
    mup,lp=u[:,:8],u[:,8:]
    K=np.mean(np.expm1(l-lp)+(mup-mu)**2*np.exp(-lp)+lp-l,axis=1)/2
    x=np.load(inputfile)
    y,yp=get(ps,"decoded"),get(pt,"decoded")
    rt=np.sum((x-y)**2,axis=1)
    rs=np.sum((x-yp)**2,axis=1)
    delta=rs-rt
    print(name)
    print("source logvar quantiles",np.quantile(l,[0,.1,.5,.9,1]))
    print("KL values",np.round(K,6))
    print("KL mean / p95 / max",K.mean(),np.quantile(K,.95),K.max())
    print("mean absolute mean/logvar error",np.abs(mu-mup).mean(),np.abs(l-lp).mean())
    print("deterministic reconstruction source mean",rt.mean(),
          "relative deterioration",delta.mean()/rt.mean(),
          "relative SE",delta.std(ddof=1)/np.sqrt(len(delta))/rt.mean())
    print("mean squared decoded discrepancy",np.mean(np.sum((y-yp)**2,axis=1)))
