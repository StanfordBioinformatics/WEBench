# WHY: Construct each target row as the coefficientwise affine upper envelope of its two breed rows.
import numpy as np
pairs=np.array([[15,19],[1,4],[14,18],[10,13],[2,7],[16,17],
                [5,6],[3,8],[0,9],[11,12]],dtype=np.int64)
A=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
new_fc2_w=np.maximum(A[pairs[:,0]],A[pairs[:,1]])
new_fc2_b=np.maximum(b[pairs[:,0]],b[pairs[:,1]])
assert new_fc2_w.shape==(10,128) and new_fc2_b.shape==(10,)
assert np.all(np.isfinite(new_fc2_w)) and np.all(np.isfinite(new_fc2_b))
assert np.max(np.abs(new_fc2_w))<=1e6 and np.max(np.abs(new_fc2_b))<=1e6
for side in (0,1):
    assert np.all(new_fc2_w-A[pairs[:,side]]>=0)
    assert np.all(new_fc2_b-b[pairs[:,side]]>=0)
np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Shapes and dtypes:",new_fc2_w.shape,new_fc2_w.dtype,new_fc2_b.shape,new_fc2_b.dtype)
print("Maximum absolute entries:",np.max(np.abs(new_fc2_w)),np.max(np.abs(new_fc2_b)))
print("Verified coefficientwise domination of both source rows in every pair.")
