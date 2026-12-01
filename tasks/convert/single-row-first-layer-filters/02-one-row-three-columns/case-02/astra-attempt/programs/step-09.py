# WHY: Compare coefficient-space properties of the constructed layer with a
# no-attenuation safeguard. This is a weight-only calculation, not a behavior test.
import numpy as np
from scipy.spatial.distance import cdist
z=np.load("/work/original_weights.npz")
m=np.load("/work/final_metric.npz")
a=np.load("/work/answer.npz")
w=z["conv1_w"]; U=m["U"]; eig=m["eig"]; p=m["params"]
wm=np.einsum("kc,ocij->okij",U,w).reshape(32,3,15)
sp=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]],float)
tp=np.array([(0,x) for x in [-1,0,1]],float)
alt=np.empty((32,3,3)); energy=np.zeros(32); err=np.zeros(32)
old_modes=np.einsum("kc,ociv->okv",U,a["conv1_w"])
old_err=np.zeros(32); gg=[]; base_list=[]
for k,ell in enumerate([p[0],p[0]*p[1],p[0]*p[1]]):
    scales=ell*2.**np.arange(6)
    def cov(x,y):
        d2=cdist(x,y,"sqeuclidean")
        return .1+.9*np.exp(-d2[:,:,None]/(2*scales**2)).mean(axis=2)
    C=cov(sp,sp); D=cov(tp,tp); T=cov(sp,tp)
    t=np.linalg.solve(D,np.ones(3)); t/=t.sum()
    P=np.linalg.solve(D,T.T).T
    P+=(1-P.sum(axis=1))[:,None]*t
    K=wm[:,k]@P
    base=wm[:,k].sum(axis=1)[:,None]*t
    detail=K-base
    es=np.einsum("oi,ij,oj->o",wm[:,k],C,wm[:,k])
    eb=np.einsum("oi,ij,oj->o",base,D,base)
    ed=np.einsum("oi,ij,oj->o",detail,D,detail)
    gain=np.clip(np.sqrt(np.maximum(es-eb,0)/np.maximum(ed,1e-18)),1.,2.)
    out=base+gain[:,None]*detail
    alt[:,k]=out
    energy+=eig[k]*np.einsum("oi,ij,oj->o",out,D,out)
    for vals,acc in [(out,err),(old_modes[:,k],old_err)]:
        acc+=eig[k]*(es+np.einsum("oi,ij,oj->o",vals,D,vals)
                         -2*np.einsum("oi,ij,oj->o",wm[:,k],T,vals))
    gg.append(gain); base_list.append(t)
alt_w=np.einsum("kc,okv->ocv",U,alt)[:,:,None,:]
print("DC-only stencils by colour mode:",np.array(base_list))
print("old largest entry index and value:",
      np.unravel_index(np.abs(a["conv1_w"]).argmax(),a["conv1_w"].shape),
      a["conv1_w"].flat[np.abs(a["conv1_w"]).argmax()])
print("old versus safeguarded maximum absolute entry:",
      np.max(np.abs(a["conv1_w"])),np.max(np.abs(alt_w)))
print("old versus safeguarded sum of coefficient metric errors:",old_err.sum(),err.sum())
print("old versus safeguarded Euclidean tensor norm:",
      np.linalg.norm(a["conv1_w"]),np.linalg.norm(alt_w))
print("safeguarded per-channel norms:",np.round(np.sqrt(energy),4))
np.savez("/work/safeguarded_projection.npz",w=alt_w,energy=energy,
         gains=np.array(gg).T,metric_error=err)
