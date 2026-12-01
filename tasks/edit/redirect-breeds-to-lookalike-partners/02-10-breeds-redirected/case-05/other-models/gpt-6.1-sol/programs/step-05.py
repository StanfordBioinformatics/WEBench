# WHY: Construct a weight-only midpoint-of-bounds merge and suppress obsolete source outputs.
import numpy as np

V=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
R=np.asarray(W["redirect"],dtype=int)
sources=R[:,0]
targets=R[:,1]
assert len(np.unique(targets))==10
assert set(sources).isdisjoint(set(targets))
assert set(sources)|set(targets)==set(range(20))

mean_w=(V[sources]+V[targets])/2
upper_w=np.maximum(V[sources],V[targets])
mean_b=(b[sources]+b[targets])/2
upper_b=np.maximum(b[sources],b[targets])

merged_w=(mean_w+upper_w)/2
merged_b=(mean_b+upper_b)/2

# A common affine shift leaves all active predictions unchanged.
# Centering makes their average logit zero, so at least one is nonnegative.
merged_w-=merged_w.mean(axis=0,keepdims=True)
merged_b-=merged_b.mean()

new_fc2_w=np.zeros((20,128),dtype=np.float64)
new_fc2_b=np.full(20,-1000.0,dtype=np.float64)
new_fc2_w[targets]=merged_w
new_fc2_b[targets]=merged_b

assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w))<=1e6
assert np.max(np.abs(new_fc2_b))<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)

print("Saved /work/answer.npz")
print("active row norms:",np.round(np.linalg.norm(merged_w,axis=1),4))
print("active weight sum residual:",np.max(np.abs(merged_w.sum(axis=0))))
print("active bias sum residual:",abs(merged_b.sum()))
print("largest weight magnitude:",np.max(np.abs(new_fc2_w)))
print("upper-bound coefficient check:",
      np.min(upper_w-V[sources]),np.min(upper_w-V[targets]),
      np.min(upper_b-b[sources]),np.min(upper_b-b[targets]))
