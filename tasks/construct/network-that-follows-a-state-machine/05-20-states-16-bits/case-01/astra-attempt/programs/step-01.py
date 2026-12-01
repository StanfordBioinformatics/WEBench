# WHY: Inspect the supplied program and encoding, without evaluating a network.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("Available arrays:", list(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", np.min(a), "max", np.max(a))
T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
s0 = np.asarray(W["initial"], dtype=np.float64)
acc = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
off = np.asarray(W["offset"], dtype=np.float64)
print("Zero transitions:", np.argmax(T0, axis=1).tolist())
print("One transitions:", np.argmax(T1, axis=1).tolist())
print("Initial state:", np.flatnonzero(s0).tolist())
print("Accepting states:", np.flatnonzero(acc).tolist())
print("Transition/initial one-hot:",
      np.all((T0 == 0) | (T0 == 1)) and np.all(T0.sum(axis=1) == 1),
      np.all((T1 == 0) | (T1 == 1)) and np.all(T1.sum(axis=1) == 1),
      np.all((s0 == 0) | (s0 == 1)) and s0.sum() == 1)
print("Encoding singular values:", np.linalg.svd(E, compute_uv=False))
print("Encoding condition number:", np.linalg.cond(E))
np.savez("/work/program_arrays.npz", transition_zero=T0, transition_one=T1,
         initial=s0, accept=acc, encoding=E, offset=off)
