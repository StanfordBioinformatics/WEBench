# WHY: Compare already-executed source and candidate outputs; do not run or fit a network.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    print("Pass 1 keys:", f.files)
    source = f["source__outputs"][0]
with np.load("/work/pass_2.npz") as f:
    print("Pass 2 keys:", f.files)
    target = f["answer__outputs"][0]
error = np.abs(target[:513] - source[::2])
print("Compared target steps 0..512 against source steps 0,2,..1024.")
print("Maximum absolute error:", error.max())
print("Per-output maximum errors:", error.max(axis=0))
assert np.all(error <= 1e-6)
