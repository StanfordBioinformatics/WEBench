# WHY: Construct the requested ten-class affine head by averaging each stated pair of source rows and biases.
import numpy as np
pairs = np.array([
    [8,9], [4,5], [3,7], [0,1], [11,12],
    [15,16], [2,6], [10,13], [14,19], [17,18]
], dtype=np.int64)
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_fc2_w = A[pairs].mean(axis=1, dtype=np.float64)
new_fc2_b = b[pairs].mean(axis=1, dtype=np.float64)
assert new_fc2_w.shape == (10,128)
assert new_fc2_b.shape == (10,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.max(np.abs(new_fc2_w)), np.max(np.abs(new_fc2_b))) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
with np.load("/work/answer.npz") as result:
    assert set(result.files) == {"new_fc2_w", "new_fc2_b"}
    assert all(result[k].dtype == np.float64 for k in result.files)
    print("Saved /work/answer.npz")
    print("Shapes:", {k: result[k].shape for k in result.files})
    print("Maximum coefficient magnitude:", max(np.max(np.abs(result[k])) for k in result.files))
