# WHY: Inspect the supplied program and affine encoding to construct weights analytically.
import numpy as np
from pathlib import Path

print("W type:", type(W).__name__)
print("W keys:", list(W.keys()))
names = ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
data = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
for name, a in data.items():
    print(name, "shape:", a.shape)
    print(a)
print("encoding condition number:", np.linalg.cond(data["encoding"]))
np.savez("/work/program_copy.npz", **data)
