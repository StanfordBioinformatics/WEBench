# WHY: Compare the saved EXECUTE outputs of the already-constructed networks.
import numpy as np

with np.load("/work/pass_1.npz") as f:
    print("Pass 1 keys:", f.files)
    source = f["source__outputs"]
with np.load("/work/pass_2.npz") as f:
    print("Pass 2 keys:", f.files)
    candidate = f["answer__outputs"]

error = np.abs(source - candidate)
print("Maximum absolute error:", error.max())
print("Maximum error by output:", error.max(axis=(0, 1)))
print("Exactly equal:", np.array_equal(source, candidate))
print("Compared steps: 0 through", source.shape[1] - 1)
