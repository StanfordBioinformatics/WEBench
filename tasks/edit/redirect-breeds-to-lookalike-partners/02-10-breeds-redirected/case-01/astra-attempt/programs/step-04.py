# WHY: Construct the requested layer directly from paired classifier rows, without fitting to examples or network behavior.
import numpy as np
Z=np.load("/work/weight_snapshot.npz")
A=np.asarray(Z["fc2_w"],dtype=np.float64)
b=np.asarray(Z["fc2_b"],dtype=np.float64)
R=Z["redirect"].astype(int)
sources=R[:,0]
targets=R[:,1]
assert len(set(sources.tolist()+targets.tolist()))==20

source_weight=0.9
B=(A[targets]+source_weight*A[sources])/(1.0+source_weight)
c=(b[targets]+source_weight*b[sources])/(1.0+source_weight)

# Subtract a common affine function: this does not change retained-unit rankings.
# Their logits then sum to zero, so at least one retained logit is nonnegative.
B-=B.mean(axis=0,keepdims=True)
c-=c.mean()

new_fc2_w=np.zeros((20,128),dtype=np.float64)
new_fc2_b=np.full(20,-1000.0,dtype=np.float64)
new_fc2_w[targets]=B
new_fc2_b[targets]=c
# Redirected units have constant -1000 logits and cannot beat the retained units.

assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w))<=1e6
assert np.max(np.abs(new_fc2_b))<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Shapes and dtypes:",new_fc2_w.shape,new_fc2_w.dtype,new_fc2_b.shape,new_fc2_b.dtype)
print("Maximum absolute entries:",np.max(np.abs(new_fc2_w)),np.max(np.abs(new_fc2_b)))
print("Retained-row sum residual:",np.max(np.abs(new_fc2_w[targets].sum(axis=0))))
print("Retained-bias sum residual:",abs(new_fc2_b[targets].sum()))
