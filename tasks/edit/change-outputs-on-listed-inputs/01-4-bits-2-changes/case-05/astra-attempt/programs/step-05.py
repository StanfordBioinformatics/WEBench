# WHY: Compare recorded EXECUTE results with the source outputs plus requested edits.
import numpy as np
actual = np.load("/work/pass_2.npz")["answer__outputs"]
required = np.load("/work/required_outputs.npy")
error = np.abs(actual - required)
print("Inputs checked:", len(actual))
print("Maximum absolute error:", float(error.max()))
print("All outputs exactly equal:", bool(np.array_equal(actual, required)))
assert np.all(error <= 1e-7)
