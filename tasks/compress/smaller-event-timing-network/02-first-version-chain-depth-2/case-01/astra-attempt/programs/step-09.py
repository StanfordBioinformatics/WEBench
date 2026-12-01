# WHY: Measure agreement using only saved EXECUTE outputs.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    source = f["source__outputs"]
with np.load("/work/pass_3.npz") as f:
    target = f["answer__outputs"]
error = np.abs(source - target)
print("Maximum absolute error:", error.max())
print("Maximum error by test:", error.max(axis=(1, 2)))
print("Maximum error by output:", error.max(axis=(0, 1)))
print("Exactly equal:", np.array_equal(source, target))
print("Compared scalar outputs:", source.size)
