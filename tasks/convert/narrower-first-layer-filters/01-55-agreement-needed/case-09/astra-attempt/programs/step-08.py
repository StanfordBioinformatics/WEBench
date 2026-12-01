# WHY: Write the selected analytic weight-only conversion in the required submission schema.
import numpy as np

source=np.load("/work/source_weights.npz")
designs=np.load("/work/gram_projection_diagnostics.npz")
w=designs["blend_0.5_0.5"].astype(np.float32).astype(np.float64)
b=source["conv1_b"].astype(np.float64).copy()

assert w.shape==(32,3,3,3) and b.shape==(32,)
assert np.isfinite(w).all() and np.isfinite(b).all()
assert max(np.max(np.abs(w)),np.max(np.abs(b)))<=1e6
assert np.array_equal(b,source["conv1_b"])
np.savez("/work/answer.npz",conv1_w=w,conv1_b=b)

print("Saved /work/answer.npz")
print("Shapes and dtypes:",w.shape,w.dtype,b.shape,b.dtype)
print("Maximum absolute coefficient:",np.max(np.abs(w)))
print("Maximum RGB DC-sum error after float32 rounding:",
      np.max(np.abs(w.sum(axis=(2,3))-source["conv1_w"].sum(axis=(2,3)))))
print("Bias identical:",np.array_equal(b,source["conv1_b"]))
print("No network executions or photograph tests were performed.")
