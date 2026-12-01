# WHY: Construct the coordinatewise-minimal affine upper envelope for each requested pair.
import numpy as np
pairs=np.array([[0,3],[6,8],[2,5],[11,17],[13,16],
                [15,19],[12,14],[7,18],[9,10],[1,4]])
A=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
new_w=np.maximum(A[pairs[:,0]],A[pairs[:,1]])
new_b=np.maximum(b[pairs[:,0]],b[pairs[:,1]])
assert new_w.shape==(10,128) and new_b.shape==(10,)
assert np.all(np.isfinite(new_w)) and np.all(np.isfinite(new_b))
assert np.max(np.abs(new_w))<=1e6 and np.max(np.abs(new_b))<=1e6
for t in (0,1):
    assert np.all(new_w>=A[pairs[:,t]])
    assert np.all(new_b>=b[pairs[:,t]])
np.savez("/work/answer.npz",
         new_fc2_w=new_w.astype(np.float64),
         new_fc2_b=new_b.astype(np.float64))
print("Saved /work/answer.npz")
print("Weight shape/dtype:",new_w.shape,new_w.dtype)
print("Bias shape/dtype:",new_b.shape,new_b.dtype)
print("Coefficientwise upper-envelope inequalities verified for all 20 source units.")
