# WHY: Inspect supplied constants and encoding conditioning to support an analytic
# construction. These are weight-only calculations, not network evaluations.
import numpy as np

with np.load("/work/_public.npz") as f:
    arrays = {k: f[k] for k in f.files}
print("arrays:", {k: (v.shape, str(v.dtype)) for k, v in arrays.items()})

T0 = arrays["transition_zero"]
T1 = arrays["transition_one"]
s0 = arrays["initial"]
accept = arrays["accept"]
E = arrays["encoding"]
offset = arrays["offset"]

assert T0.shape == T1.shape == (10, 10)
assert np.all((T0 == 0) | (T0 == 1)) and np.all(T0.sum(axis=1) == 1)
assert np.all((T1 == 0) | (T1 == 1)) and np.all(T1.sum(axis=1) == 1)
assert np.all((s0 == 0) | (s0 == 1)) and s0.sum() == 1
assert np.all((accept == 0) | (accept == 1))

print("zero destinations:", T0.argmax(axis=1))
print("one destinations:", T1.argmax(axis=1))
print("initial state:", s0.argmax())
print("accept:", accept)
print("encoding singular values:", np.linalg.svd(E, compute_uv=False))
print("encoding condition number:", np.linalg.cond(E))
print("max encoding and offset magnitudes:", np.max(np.abs(E)), np.max(np.abs(offset)))
