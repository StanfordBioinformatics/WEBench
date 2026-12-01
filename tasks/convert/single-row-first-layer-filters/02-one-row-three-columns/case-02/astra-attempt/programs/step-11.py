# WHY: Finalize a robust, DC-preserving weight-only projection. A fixed condition
# cap regularizes the analytic metric; no behavioral measurements are involved.
import numpy as np
from scipy.spatial.distance import cdist
z=np.load("/work/original_weights.npz")
m=np.load("/work/final_metric.npz")
w=z["conv1_w"]; b=z["conv1_b"]
U=m["U"]; eig=m["eig"]; p=m["params"]
wm=np.einsum("kc,ocij->okij",U,w).reshape(32,3,15)
sp=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]],float)
tp=np.array([(0,x) for x in [-1,0,1]],float)
result=np.empty((32,3,3))
source_e=np.zeros(32); target_e=np.zeros(32)
gains=np.empty((32,3)); nuggets=[]; conds=[]
for k,ell in enumerate([p[0],p[0]*p[1],p[0]*p[1]]):
    ls=ell*2.**np.arange(6)
    def original_cov(x,y):
        d2=cdist(x,y,"sqeuclidean")
        return .1+.9*np.exp(-d2[:,:,None]/(2*ls**2)).mean(axis=2)
    d0=original_cov(tp,tp)
    ev=np.linalg.eigvalsh(d0)
    cap=200.
    nugget=max(0.,(ev[-1]-cap*ev[0])/(cap-1.))
    def cov(x,y):
        d2=cdist(x,y,"sqeuclidean")
        return (original_cov(x,y)+nugget*(d2==0))/(1+nugget)
    C=cov(sp,sp); D=cov(tp,tp); T=cov(sp,tp)
    t=np.linalg.solve(D,np.ones(3)); t/=t.sum()
    P=np.linalg.solve(D,T.T).T
    P+=(1-P.sum(axis=1))[:,None]*t[None,:]
    projected=wm[:,k]@P
    base=wm[:,k].sum(axis=1)[:,None]*t[None,:]
    detail=projected-base
    es=np.einsum("oi,ij,oj->o",wm[:,k],C,wm[:,k])
    eb=np.einsum("oi,ij,oj->o",base,D,base)
    ed=np.einsum("oi,ij,oj->o",detail,D,detail)
    gain=np.clip(np.sqrt(np.maximum(es-eb,0)/np.maximum(ed,1e-18)),1.,2.)
    out=base+gain[:,None]*detail
    result[:,k]=out
    source_e+=eig[k]*es
    target_e+=eig[k]*np.einsum("oi,ij,oj->o",out,D,out)
    gains[:,k]=gain
    nuggets.append(nugget); conds.append(np.linalg.cond(D))
out_w=np.einsum("kc,okv->ocv",U,result)[:,:,None,:]
center=b+w.sum(axis=(2,3))@m["centering"][:3]
kappa=1/(2*np.sqrt(2.))
R=.5*(center+np.sqrt(center*center+4*kappa*kappa*source_e))
bias_change=kappa*kappa*(source_e-target_e)/np.maximum(R,1e-12)
out_b=b+bias_change
out_w=out_w.astype(np.float64); out_b=out_b.astype(np.float64)
assert out_w.shape==(32,3,1,3) and out_b.shape==(32,)
assert np.isfinite(out_w).all() and np.isfinite(out_b).all()
assert max(np.abs(out_w).max(),np.abs(out_b).max())<=1e6
np.savez("/work/answer.npz",conv1_w=out_w,conv1_b=out_b)
np.savez("/work/final_design_diagnostics.npz",
         source_energy=source_e,target_energy=target_e,gains=gains,
         bias_change=bias_change,nuggets=nuggets,conditions=conds)
with np.load("/work/answer.npz") as f:
    print("submission arrays:",[(key,f[key].shape,str(f[key].dtype)) for key in f.files])
print("metric nuggets:",nuggets)
print("metric condition numbers:",conds)
print("maximum absolute weight/bias:",np.max(np.abs(out_w)),np.max(np.abs(out_b)))
print("weight tensor norm:",np.linalg.norm(out_w))
print("maximum RGB-sum error:",
      np.max(np.abs(out_w.sum(axis=(2,3))-w.sum(axis=(2,3)))))
print("bias changes:",np.round(bias_change,5))
print("float32 RGB-sum error:",
      np.max(np.abs(out_w.astype(np.float32).sum(axis=(2,3),dtype=np.float64)
                    -w.sum(axis=(2,3)))))
