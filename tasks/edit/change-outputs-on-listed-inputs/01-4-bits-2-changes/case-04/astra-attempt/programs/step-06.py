# WHY: Verify already-measured EXECUTE outputs against the required values; weights remain unchanged.
import numpy as np

actual = np.load("/work/pass_2.npz")["answer__outputs"]
expected = np.load("/work/expected.npy")
error = np.abs(actual - expected)
print("Maximum absolute error:", error.max())
print("All 16 inputs pass:", bool(np.all(error <= 1e-7)))
assert np.all(error <= 1e-7)
