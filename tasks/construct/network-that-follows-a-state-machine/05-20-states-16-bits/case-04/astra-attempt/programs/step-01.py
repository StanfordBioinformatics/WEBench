# WHY: Inspect the supplied program and affine encoding without evaluating any network.
import numpy as np

print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype, "max_abs", np.max(np.abs(a)))

E = np.asarray(W["encoding"], dtype=np.float64)
print("encoding condition number:", np.linalg.cond(E))
D = np.linalg.inv(E)
print("inverse residual infinity norm:", np.linalg.norm(E @ D - np.eye(16), ord=np.inf))
for name in ("transition_zero", "transition_one"):
    a = np.asarray(W[name])
    print(name, "binary:", np.all((a == 0) | (a == 1)),
          "one-hot rows:", np.all(a.sum(axis=1) == 1))
print("initial:", W["initial"])
print("accept:", W["accept"])
np.savez("/work/source_arrays.npz", **{
    name: np.asarray(W[name]) for name in
    ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset")
})
