# WHY: Inspect the supplied program and encoding to construct weights directly,
# without evaluating a network on any input.
import numpy as np

print("W type:", type(W).__name__)
print("W keys:", list(W.keys()))
names = ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
arrays = {name: np.asarray(W[name], dtype=np.float64) for name in names}
for name, a in arrays.items():
    print(name, "shape", a.shape)
for name in ["transition_zero", "transition_one", "initial", "accept"]:
    print(name, arrays[name])
E = arrays["encoding"]
print("encoding condition number:", np.linalg.cond(E))
print("encoding max absolute entry:", np.max(np.abs(E)))
print("offset max absolute entry:", np.max(np.abs(arrays["offset"])))
np.savez("/work/program_arrays.npz", **arrays)
