# WHY: Construct the paired-breed affine upper envelopes using only supplied weights and h >= 0.
import numpy as np

pairs = np.array([
    [8,9], [4,5], [3,7], [0,1], [11,12],
    [15,16], [2,6], [10,13], [14,19], [17,18]
], dtype=np.int64)
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)

new_fc2_w = np.maximum(A[pairs[:,0]], A[pairs[:,1]])
new_fc2_b = np.maximum(b[pairs[:,0]], b[pairs[:,1]])

assert new_fc2_w.shape == (10,128)
assert new_fc2_b.shape == (10,)
assert new_fc2_w.dtype == new_fc2_b.dtype == np.dtype("float64")
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()) <= 1e6

for side in range(2):
    assert np.all(new_fc2_w >= A[pairs[:,side]])
    assert np.all(new_fc2_b >= b[pairs[:,side]])

np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
with np.load("/work/answer.npz") as z:
    assert set(z.files) == {"new_fc2_w", "new_fc2_b"}
    print({k: (z[k].shape, str(z[k].dtype)) for k in z.files})
print("Coefficientwise upper-envelope inequalities verified for all 20 breed rows.")
print("No network executions or photograph accuracy tests were performed.")
