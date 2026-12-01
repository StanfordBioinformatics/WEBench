# WHY: Finalize the selected DC- and spectral-norm-preserving conversion and verify its tensor contents.
import numpy as np
candidate=np.load("/work/balanced.npz")
w=np.asarray(candidate["conv1_w"],dtype=np.float64)
b=np.asarray(candidate["conv1_b"],dtype=np.float64)
assert w.shape==(32,3,3,3) and b.shape==(32,)
assert np.isfinite(w).all() and np.isfinite(b).all()
assert np.max(np.abs(w))<=1e6 and np.max(np.abs(b))<=1e6
assert np.array_equal(b,np.asarray(W["conv1_b"]))
np.savez("/work/answer.npz",conv1_w=w,conv1_b=b)
print("Saved /work/answer.npz")
print("Shapes and dtypes:",w.shape,w.dtype,b.shape,b.dtype)
print("Maximum absolute weight:",np.max(np.abs(w)))
print("Bias unchanged:",np.array_equal(b,np.asarray(W["conv1_b"])))
print("Maximum colour-DC error:",
      np.max(np.abs(w.sum(axis=(2,3))-np.asarray(W["conv1_w"]).sum(axis=(2,3)))))
