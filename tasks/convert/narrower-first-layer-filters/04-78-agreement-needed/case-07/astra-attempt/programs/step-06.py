# WHY: Write the chosen weights-only kernel reduction in the required schema
# and verify numerical properties, without running a network.
import numpy as np
z=np.load("/work/source_weights.npz")
d=np.load("/work/kernel_design.npz")
wc=d["adjusted"].reshape(32,3,3,3)
w=np.einsum("ac,oahw->ochw",d["q"],wc)
w=w.astype(np.float32).astype(np.float64)
b=z["conv1_b"].astype(np.float64).copy()
assert w.shape==(32,3,3,3) and b.shape==(32,)
assert np.isfinite(w).all() and np.isfinite(b).all()
assert max(np.max(np.abs(w)),np.max(np.abs(b)))<=1e6
assert np.array_equal(b,z["conv1_b"])
np.savez("/work/answer.npz",conv1_w=w,conv1_b=b)
print("Saved /work/answer.npz")
print("Shapes and dtypes:",w.shape,w.dtype,b.shape,b.dtype)
print("Maximum absolute weight:",np.max(np.abs(w)))
print("Maximum RGB-sum discrepancy after float32 rounding:",
      np.max(np.abs(w.sum(axis=(2,3))-z["conv1_w"].sum(axis=(2,3)))))
print("Bias unchanged:",np.array_equal(b,z["conv1_b"]))
