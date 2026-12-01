# WHY: Compare EXECUTE results for the already-written candidate; do not run networks or alter weights.
import numpy as np
P1 = np.load("/work/pass_1.npz")
P2 = np.load("/work/pass_2.npz")
print("Pass 1 keys:", P1.files)
print("Pass 2 keys:", P2.files)
source = P1["source__outputs"][0]
candidate = P2["answer__outputs"][0]
reference = source[::3]
observed = candidate[:len(reference)]
error = np.abs(observed-reference)
print("Compared target steps:", 0, "through", len(reference)-1)
print("Maximum absolute error:", float(error.max()))
print("Exactly equal:", bool(np.array_equal(observed,reference)))

A = np.load("/work/answer.npz")
assert set(A.files) == {"W","b","V","c","h0"}
for name, shape in {"W":(6,6),"b":(6,),"V":(4,6),"c":(4,),"h0":(6,)}.items():
    arr = A[name]
    assert arr.shape == shape and arr.dtype == np.float64
    assert np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 1e12
    assert np.all(arr == np.rint(arr))
print("Submission uses only bounded float64 integers.")
