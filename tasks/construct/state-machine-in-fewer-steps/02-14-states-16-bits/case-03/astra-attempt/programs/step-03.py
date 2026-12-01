# WHY: Inspect program weights and encoding conditioning; no input or network evaluation.
import numpy as np
for name, value in W.items():
    a = np.asarray(value)
    print(name, "shape", a.shape, "dtype", a.dtype,
          "range", (float(np.min(a)), float(np.max(a))))
T0 = np.asarray(W["transition_zero"])
T1 = np.asarray(W["transition_one"])
s0 = np.asarray(W["initial"])
accept = np.asarray(W["accept"])
E = np.asarray(W["encoding"])
o = np.asarray(W["offset"])
assert np.all((T0 == 0) | (T0 == 1)) and np.all(T0.sum(axis=1) == 1)
assert np.all((T1 == 0) | (T1 == 1)) and np.all(T1.sum(axis=1) == 1)
assert np.all((s0 == 0) | (s0 == 1)) and s0.sum() == 1
assert np.all((accept == 0) | (accept == 1))
print("zero destinations:", np.argmax(T0, axis=1))
print("one destinations:", np.argmax(T1, axis=1))
print("initial index:", np.argmax(s0))
print("accept:", accept)
print("encoding singular values:", np.linalg.svd(E, compute_uv=False))
print("encoding condition number:", np.linalg.cond(E))
print("encoding infinity norm:", np.linalg.norm(E, ord=np.inf))
print("offset infinity norm:", np.linalg.norm(o, ord=np.inf))
