# WHY: Construct the target layer from analytic coefficient projections,
# capped mode-wise norm restoration, and a closed-form norm-deficit bias correction.
# No network is evaluated, and no examples, outputs, or activations are used.
import numpy as np
from scipy.spatial.distance import cdist
z=np.load("/work/original_weights.npz")
m=np.load("/work/final_metric.npz")
w=z["conv1_w"]; b=z["conv1_b"]
U=m["U"]; eig=m["eig"]; par=m["params"]
source_pos=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]],float)
target_pos=np.array([(0,x) for x in [-1,0,1]],float)
lengths=[par[0],par[0]*par[1],par[0]*par[1]]
wm=np.einsum("kc,ocij->okij",U,w).reshape(32,3,15)
dc=wm.sum(axis=-1)
target_modes=np.empty((32,3,3))
source_modes_energy=np.empty((32,3))
target_modes_energy=np.empty((32,3))
gains=np.empty((32,3))
projections=[]; bases=[]
for k,ell in enumerate(lengths):
    scales=ell*2.**np.arange(6)
    def cov(a,bb):
        d2=cdist(a,bb,"sqeuclidean")
        return .1+.9*np.exp(-d2[:,:,None]/(2*scales**2)).mean(axis=2)
    C=cov(source_pos,source_pos)
    D=cov(target_pos,target_pos)
    T=cov(source_pos,target_pos)
    t=np.linalg.solve(D,np.ones(3)); t/=t.sum()
    P=np.linalg.solve(D,T.T).T
    P+=(1-P.sum(axis=1))[:,None]*t[None,:]
    projected=wm[:,k]@P
    base=dc[:,k,None]*t[None,:]
    detail=projected-base
    e_source=np.einsum("oi,ij,oj->o",wm[:,k],C,wm[:,k])
    e_base=np.einsum("oi,ij,oj->o",base,D,base)
    e_detail=np.einsum("oi,ij,oj->o",detail,D,detail)
    gain=np.sqrt(np.maximum(e_source-e_base,0)/np.maximum(e_detail,1e-18))
    gain=np.clip(gain,0.,2.)
    result=base+gain[:,None]*detail
    target_modes[:,k]=result
    gains[:,k]=gain
    source_modes_energy[:,k]=e_source
    target_modes_energy[:,k]=np.einsum("oi,ij,oj->o",result,D,result)
    projections.append(P); bases.append(t)
target_w=np.einsum("kc,okv->ocv",U,target_modes)[:,:,None,:]
es=source_modes_energy@eig
et=target_modes_energy@eig
mu=m["centering"][:3]
center=b+w.sum(axis=(2,3))@mu
# Closed-form norm calibration:
# R(c,s) = (c + sqrt(c*c + 4*kappa*kappa*s*s))/2.
# Holding R fixed gives delta_bias = kappa^2 * (es-et) / R.
# kappa is the fixed unit-variance Laplace positive-part scale.
kappa=1/(2*np.sqrt(2.))
R=.5*(center+np.sqrt(center*center+4*kappa*kappa*es))
delta_bias=kappa*kappa*(es-et)/np.maximum(R,1e-12)
target_b=b+delta_bias
target_w=np.asarray(target_w,dtype=np.float64)
target_b=np.asarray(target_b,dtype=np.float64)
assert target_w.shape==(32,3,1,3) and target_b.shape==(32,)
assert np.isfinite(target_w).all() and np.isfinite(target_b).all()
assert np.max(np.abs(target_w))<=1e6 and np.max(np.abs(target_b))<=1e6
np.savez("/work/answer.npz",conv1_w=target_w,conv1_b=target_b)
np.savez("/work/design_diagnostics.npz",
         gains=gains,source_energy=es,target_energy=et,
         bias_change=delta_bias,projections=np.array(projections),
         dc_bases=np.array(bases),source_mode_energy=source_modes_energy,
         target_mode_energy=target_modes_energy)
print("file: /work/answer.npz")
print("maximum absolute weight/bias:",np.max(np.abs(target_w)),np.max(np.abs(target_b)))
print("maximum RGB-sum error:",
      np.max(np.abs(target_w.sum(axis=(2,3))-w.sum(axis=(2,3)))))
print("per-channel: source norm, target norm, mode gains (L,RB,GO), bias change")
for i in range(32):
    print(i,*np.round(np.r_[np.sqrt(es[i]),np.sqrt(et[i]),gains[i],delta_bias[i]],5))
print("final biases:",np.round(target_b,5))
