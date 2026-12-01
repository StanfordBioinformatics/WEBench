# WHY: Inspect the supplied program and encoding to design the weights algebraically; no network is evaluated.
import numpy as np
from pathlib import Path

print("Available arrays:", sorted(W.keys()))
for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype)
    if name != "encoding":
        print(a)
E = np.asarray(W["encoding"], dtype=np.float64)
sv = np.linalg.svd(E, compute_uv=False)
print("Encoding singular values:", sv)
print("Encoding condition number:", sv[0] / sv[-1])
print("Work directory:", [p.name for p in Path("/work").iterdir()])
np.savez("/work/program_arrays.npz", **{
    name: np.asarray(W[name], dtype=np.float64)
    for name in ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset")
})
