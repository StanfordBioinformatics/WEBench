# WHY: Write the chosen analytical weight transformation and verify its numerical constraints and weight-domain preservation properties.
import numpy as np
D=np.load("/work/source_weights.npz")
A=np.load("/work/projection_analysis.npz")
Q=A["Q"]; v=A["padded"]; tidx=A["tidx"]
ms=A["mean_source"]; K=A["Kpad"]
wc=np.einsum("ac,ocij->oaij",Q,D["conv1_w"]).reshape(32,45)
new_w=np.einsum("ac,oaij->ocij",Q,v.reshape(32,3,3,3))
new_b=D["conv1_b"]+wc@ms-v@ms[tidx]
# Store the exact float32 values the target will use, in the required float64 dtype.
new_w=new_w.astype(np.float32).astype(np.float64)
new_b=new_b.astype(np.float32).astype(np.float64)
np.savez("/work/answer.npz",conv1_w=new_w,conv1_b=new_b)
assert new_w.shape==(32,3,3,3) and new_b.shape==(32,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.max(np.abs(new_w)),np.max(np.abs(new_b)))<=1e6
vn=np.einsum("ac,ocij->oaij",Q,new_w).reshape(32,27)
Kt=K[np.ix_(tidx,tidx)]
source_energy=np.einsum("oi,ij,oj->o",wc,K,wc)
target_energy=np.einsum("oi,ij,oj->o",vn,Kt,vn)
e=-wc.copy(); e[:,tidx]+=vn
error=np.einsum("oi,ij,oj->o",e,K,e)
dc_error=np.max(np.abs(new_w.sum((2,3))-D["conv1_w"].sum((2,3))))
mean_error=np.max(np.abs(new_b+vn@ms[tidx]-D["conv1_b"]-wc@ms))
print("Saved /work/answer.npz")
print("Shapes/dtypes:",new_w.shape,new_w.dtype,new_b.shape,new_b.dtype)
print("Maximum absolute submitted entry:",max(np.abs(new_w).max(),np.abs(new_b).max()))
print("Maximum RGB DC-sum error after float32 rounding:",dc_error)
print("Maximum relative prior-energy error:",np.max(np.abs(target_energy/source_energy-1)))
print("Maximum prior-mean identity error:",mean_error)
print("Relative padding-aware kernel quadratic error:",error.sum()/source_energy.sum())
print("Per-filter prior-weighted kernel cosine:",
      np.round(np.einsum("oi,ij,oj->o",vn,K[tidx,:],wc)/
               np.sqrt(source_energy*target_energy),4))
print("Network executions performed: none.")
