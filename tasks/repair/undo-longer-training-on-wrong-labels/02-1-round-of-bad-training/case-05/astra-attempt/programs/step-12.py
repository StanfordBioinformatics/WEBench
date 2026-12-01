# WHY: Estimate a nonuniform output-offset component from weight correlations, subject to the known sign of missing-label updates.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz"); di=np.load("/work/weight_diagnostics.npz")
r=np.load("/work/refined_weight_inverse.npz")
A=z["fc1_w"]; B=z["fc2_w"]; delta=di["first_layer_displacement"]
recv=np.array([11,11,10,10,10,11]); donors=np.array([2,3,4,7,8,9])
amp=1.029775
ts=np.where(recv==10,.213554,.400229)
At=A-amp*delta[:,None]+(r["D"]*ts[None,:])@r["F"]
rr=At.mean(1); rr=rr-rr.mean()
dd=delta-delta.mean()
mask=~np.eye(128,dtype=bool)
def G(X,center):
    if center:X=X-X.mean(1,keepdims=True)
    gg=X@X.T; dn=np.sqrt(np.maximum(np.diag(gg),1e-20))
    return gg/np.outer(dn,dn)
def corr(g,h):return np.corrcoef(g[mask],h[mask])[0,1]
def out(p):
    a,c,kd,kr,ld,lr=p
    Bt=B.copy()
    Bt[donors]+=a+kd*rr+ld*dd
    Bt[[10,11]]-=c+kr*rr+lr*dd
    return Bt
np.set_printoptions(precision=6,suppress=True)
fits=[]
for cent in [False,True]:
    target=G(At,cent)
    fun=lambda p:-corr(target,G(out(p).T,True))
    for label,free in [("constant",[0,1]),("row-mean",[0,1,2,3]),("row-mean+drift",list(range(6)))]:
        def expand(x):
            p=np.zeros(6);p[free]=x;return p
        def cons(x):
            p=expand(x)
            return p[0]+p[2]*rr+p[4]*dd
        bnds=[(0,.06),(0,.07),(-2,2),(-2,2),(-2,2),(-2,2)]
        init=np.array([.0245,.0156,0,0,0,0])[free]
        op=minimize(lambda x:fun(expand(x)),init,method="SLSQP",
                    bounds=[bnds[i] for i in free],constraints=[{"type":"ineq","fun":cons}],
                    options={"ftol":1e-11,"maxiter":300})
        pp=expand(op.x)
        diff=out(pp)-B
        print("center",cent,label,"a,c,kd,kr,ld,lr",pp,"corr",-op.fun,
              "donor correction range",diff[donors].min(),diff[donors].max(),
              "receiver correction range",diff[[10,11]].min(),diff[[10,11]].max())
        if label=="row-mean+drift":fits.append(pp)
np.savez("/work/nonuniform_output_diagnostic.npz",fc1_w=At,parameters=np.mean(fits,axis=0),row_mean=rr,drift=dd)
