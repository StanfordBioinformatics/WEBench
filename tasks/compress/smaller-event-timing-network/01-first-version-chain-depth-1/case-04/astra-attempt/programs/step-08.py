# WHY: Compare recorded EXECUTE outputs only; do not run networks or alter weights.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    ys = f["source__outputs"]
with np.load("/work/pass_3.npz") as f:
    yt = f["answer__outputs"]
error = np.abs(ys - yt)
print("Measured steps: 0 through 1024")
print("Maximum absolute error:", float(error.max()))
print("Exactly equal:", np.array_equal(ys, yt))
print("Mismatched scalar outputs:", int(np.count_nonzero(error)))
