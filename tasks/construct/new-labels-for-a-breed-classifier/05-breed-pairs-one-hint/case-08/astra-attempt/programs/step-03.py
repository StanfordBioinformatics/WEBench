# WHY: Construct the paired-breed upper-envelope layer directly from weights, with no fitting or network execution.
import numpy as np
D=np.load("/work/source_head.npz")
A=D["fc2_w"]
b=D["fc2_b"]
pairs=D["pairs"]
new_fc2_w=np.maximum(A[pairs[:,0]],A[pairs[:,1]]).astype(np.float64)
new_fc2_b=np.maximum(b[pairs[:,0]],b[pairs[:,1]]).astype(np.float64)

assert new_fc2_w.shape==(10,128)
assert new_fc2_b.shape==(10,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w)) <= 1e6
assert np.max(np.abs(new_fc2_b)) <= 1e6
for k,(i,j) in enumerate(pairs):
    assert np.all(new_fc2_w[k]>=A[i]) and np.all(new_fc2_w[k]>=A[j])
    assert new_fc2_b[k]>=b[i] and new_fc2_b[k]>=b[j]

np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Shapes:",new_fc2_w.shape,new_fc2_b.shape)
print("Dtypes:",new_fc2_w.dtype,new_fc2_b.dtype)
print("Maximum absolute entries:",np.max(np.abs(new_fc2_w)),np.max(np.abs(new_fc2_b)))
print("Verified coefficientwise dominance for all ten pairs.")
