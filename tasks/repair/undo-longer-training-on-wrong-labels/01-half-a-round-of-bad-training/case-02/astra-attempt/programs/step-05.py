# WHY: Estimate a bounded first-layer drift using weight-only regressions and the known relabelling contrasts.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/weights.npz"); A=D["fc1_w"]; B=D["fc2_w"]
m=A.mean(1); r=np.linalg.norm(A-m[:,None],axis=1)
n=np.linalg.norm(B-B.mean(0),axis=0)
cs=np.zeros((2,12)); cs[0,2]=3; cs[0,[3,8,10]]=-1
cs[1,4]=3; cs[1,[0,1,7]]=-1
ds=cs@B
# Scaled controls describe cumulative weight specialization, not network activations.
X=np.column_stack([np.ones(128),(r-.72)/.05,(n-.25)/.05])
gate=np.clip((r-.58)/.12,0,1)
models={}
for typ in ["linear","tanh","tanh_gated","two_tanh","two_tanh_gated"]:
    gated=typ.endswith("gated")
    gg=gate if gated else np.ones(128)
    if typ=="linear":
        Z=np.column_stack([X,ds.T])
        p=np.linalg.lstsq(Z,m,rcond=None)[0]
        pred=Z@p; shift=ds.T@p[-2:]
    elif typ.startswith("two"):
        def fun(p):
            u=gg*(p[3]*np.tanh((ds[0]-p[5])/p[7])+
                  p[4]*np.tanh((ds[1]-p[6])/p[8]))
            return X@p[:3]+u
        lo=[-.06,-.04,-.04,0,0,-.25,-.25,.03,.03]
        hi=[.04,.04,.04,.045,.045,.3,.3,2,2]
        fit=least_squares(lambda p:fun(p)-m,
                         [-.003,.003,.003,.015,.015,.04,.04,.4,.4],
                         bounds=(lo,hi),loss="soft_l1",f_scale=.006,max_nfev=3000)
        p=fit.x; pred=fun(p); shift=pred-X@p[:3]
    else:
        def fun(p):
            u=gg*p[3]*np.tanh((ds[0]+p[4]*ds[1]-p[5])/p[6])
            return X@p[:3]+u
        fit=least_squares(lambda p:fun(p)-m,
                         [-.003,.003,.003,.022,1,.08,.4],
                         bounds=([-.06,-.04,-.04,0,.2,-.3,.03],
                                 [.04,.04,.04,.055,3,.5,2]),
                         loss="soft_l1",f_scale=.006,max_nfev=3000)
        p=fit.x; pred=fun(p); shift=pred-X@p[:3]
    res=m-pred
    models[typ]=(p,pred,shift)
    print(typ,"params",np.round(p,6),"rms",np.sqrt(np.mean(res*res)),
          "median abs",np.median(abs(res)),"shift mean/std",shift.mean(),shift.std())
    print("corrected m quantiles",np.round(np.quantile(m-shift,[0,.1,.25,.5,.75,.9,1]),5))
    print("maxres neurons",np.argsort(abs(res))[-8:])
np.savez("/work/mean_shift_models.npz",**{
    typ.replace("+","_")+"_"+key:val
    for typ,(p,pred,shift) in models.items()
    for key,val in [("params",p),("pred",pred),("shift",shift)]})
