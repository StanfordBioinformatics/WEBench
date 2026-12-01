# WHY: Inspect only supplied weights, validate the finite-state assumptions,
# and quantify the conditioning of the affine encoding.
import numpy as np

for name, arr in W.items():
    arr = np.asarray(arr)
    print(name, arr.shape, arr.dtype, "range", (arr.min(), arr.max()))
T0 = np.asarray(W["transition_zero"])
T1 = np.asarray(W["transition_one"])
initial = np.asarray(W["initial"])
accept = np.asarray(W["accept"])
E = np.asarray(W["encoding"])
off = np.asarray(W["offset"])
assert T0.shape == T1.shape == (20, 20)
assert all(np.all((T == 0) | (T == 1)) and
           np.all(np.sum(T, axis=1) == 1) for T in (T0, T1))
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))
print("initial state:", np.flatnonzero(initial))
print("zero destinations:", T0.argmax(axis=1))
print("one destinations:", T1.argmax(axis=1))
print("accepting states:", np.flatnonzero(accept))
print("encoding singular values:", np.linalg.svd(E, compute_uv=False))
print("encoding infinity condition:", np.linalg.cond(E, np.inf))
print("encoding:", E)
print("offset:", off)
