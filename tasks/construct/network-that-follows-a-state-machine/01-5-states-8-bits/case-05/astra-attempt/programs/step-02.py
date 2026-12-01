# WHY: Inspect the supplied program and affine encoding; save unchanged copies for construction.
import numpy as np

names = ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset")
arrays = {name: np.asarray(W[name], dtype=np.float64) for name in names}
for name, array in arrays.items():
    print(name, array.shape)
    print(array)
print("encoding rank:", np.linalg.matrix_rank(arrays["encoding"]))
print("encoding condition number:", np.linalg.cond(arrays["encoding"]))
np.savez("/work/program.npz", **arrays)
