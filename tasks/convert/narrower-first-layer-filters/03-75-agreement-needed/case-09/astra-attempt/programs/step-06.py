# WHY: Construct the 3x3 layer by constrained coefficient projection.
# Preserve each RGB kernel sum, then restore each filter's spectral norm where
# feasible. All quantities come from weights, geometry, and an analytic metric.
import numpy as np
S=np.load("/work/source_weights.npz")
w=S["conv1_w"].reshape(32,3,15)
b=S["conv1_b"].astype(np.float64)
M=np.load("/work/weight_metrics.npz")
# The simplest padding-aware metric from the coefficient-balancing calculation.
C=M["p1m0_C"]
R=M["p1m0_R"]
coords=np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)])
keep=np.flatnonzero(np.abs(coords[:,1])<=1)
K=C[np.ix_(keep,keep)]
T=np.linalg.solve(K,C[keep,:]).T
one=np.ones(9)
base=np.linalg.solve(K,one)
base/=base.sum()
dc=w.sum(axis=2)
v_base=dc[:,:,None]*base[None,None,:]
v_proj=w@T
v_proj+=(dc-v_proj.sum(axis=2))[:,:,None]*base[None,None,:]
v_res=v_proj-v_base

def norm2(a,Q):
    return np.einsum("oci,ij,odj,cd->o",a,Q,a,R)
E_src=norm2(w,C)
E_base=norm2(v_base,K)
E_res=norm2(v_res,K)
possible=E_src>E_base
g=np.ones(32)
g[possible]=np.sqrt((E_src[possible]-E_base[possible])/E_res[possible])
# If DC and norm constraints are incompatible, retain the least-error DC projection.
v=v_base+g[:,None,None]*v_res
E_final=norm2(v,K)
def error2(a):
    err=w.copy()
    err[:,:,keep]-=a
    return norm2(err,C)
print("DC basis:\n",base.reshape(3,3))
print("exterior top-left coefficient map:\n",T[0].reshape(3,3))
print("All norm constraints feasible:",np.all(possible))
print("index/source norm/base norm/projection norm/final norm/gain/"
      "relative projection error/relative final error")
print(np.round(np.c_[np.arange(32),np.sqrt(E_src),np.sqrt(E_base),
                     np.sqrt(norm2(v_proj,K)),np.sqrt(E_final),g,
                     error2(v_proj)/E_src,error2(v)/E_src],5))
out=v.reshape(32,3,3,3).astype(np.float64)
assert np.isfinite(out).all()
assert np.max(np.abs(out))<1e6
assert np.max(np.abs(out.sum(axis=(2,3))-dc))<1e-10
np.savez("/work/answer.npz",conv1_w=out,conv1_b=b)
np.savez("/work/projection_details.npz",C=C,R=R,keep=keep,
         gain=g,source_energy=E_src,final_energy=E_final,
         projection=v_proj.reshape(32,3,3,3))
print("Saved /work/answer.npz")
print("maximum coefficient magnitude:",np.max(np.abs(out)))
print("maximum DC-sum discrepancy:",np.max(np.abs(out.sum(axis=(2,3))-dc)))
print("biases unchanged:",np.array_equal(b,S["conv1_b"]))
