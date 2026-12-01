# WHY: Inspect only supplied weights and verify the assumptions needed by the exact circuit construction.
import numpy as np

for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "range", (float(a.min()), float(a.max())))
T0 = np.asarray(W["transition_zero"])
T1 = np.asarray(W["transition_one"])
initial = np.asarray(W["initial"])
accept = np.asarray(W["accept"])
E = np.asarray(W["encoding"])
o = np.asarray(W["offset"])
assert np.all((T0 == 0) | (T0 == 1)) and np.all(T0.sum(axis=1) == 1)
assert np.all((T1 == 0) | (T1 == 1)) and np.all(T1.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))
print("zero destinations:", T0.argmax(axis=1))
print("one destinations:", T1.argmax(axis=1))
print("initial:", initial)
print("accept:", accept)
print("encoding singular values:", np.linalg.svd(E, compute_uv=False))
print("encoding:", E)
print("offset:", o)
np.savez("/work/program.npz", **{k: np.asarray(v) for k, v in W.items()})
