# WHY: Write the selected, entirely weight-derived first-layer conversion in the required schema.
import numpy as np
c=np.load("/work/blend.npz")
s=np.load("/work/source_weights.npz")
w=np.array(c["conv1_w"],dtype=np.float64)
b=np.array(s["conv1_b"],dtype=np.float64)
assert w.shape==(32,3,3,3) and b.shape==(32,)
assert np.isfinite(w).all() and np.isfinite(b).all()
assert np.max(np.abs(w))<=1e6 and np.max(np.abs(b))<=1e6
np.savez("/work/answer.npz",conv1_w=w,conv1_b=b)
print("Saved /work/answer.npz")
print("Shapes/dtypes:",w.shape,w.dtype,b.shape,b.dtype)
print("Maximum magnitudes:",np.max(np.abs(w)),np.max(np.abs(b)))
print("RGB-sum preservation error:",
      np.max(np.abs(w.sum(axis=(2,3))-s["conv1_w"].sum(axis=(2,3)))))
print("Biases unchanged:",np.array_equal(b,s["conv1_b"]))
