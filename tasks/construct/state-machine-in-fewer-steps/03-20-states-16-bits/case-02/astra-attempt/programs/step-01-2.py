# WHY: Inspect the supplied program and encoding using weights only; no network is evaluated.
import numpy as np

print("Available arrays:", sorted(W.keys()))
for name in ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]:
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)

T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
s0 = np.asarray(W["initial"], dtype=np.float64)
acc = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)

print("T0 one-hot rows:", bool(np.all((T0 == 0) | (T0 == 1)) and np.all(T0.sum(axis=1) == 1)))
print("T1 one-hot rows:", bool(np.all((T1 == 0) | (T1 == 1)) and np.all(T1.sum(axis=1) == 1)))
print("Initial one-hot:", bool(np.all((s0 == 0) | (s0 == 1)) and s0.sum() == 1))
print("Accept binary:", bool(np.all((acc == 0) | (acc == 1))))
print("Encoding condition number:", np.linalg.cond(E))
print("Encoding and offset max magnitudes:", np.abs(E).max(), np.abs(W["offset"]).max())

np.savez("/work/program_arrays.npz", **{
    k: np.asarray(W[k], dtype=np.float64)
    for k in ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
})
