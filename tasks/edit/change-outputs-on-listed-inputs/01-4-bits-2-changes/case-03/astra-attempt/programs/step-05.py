# WHY: Verify EXECUTE pass 2 against pass 1 with the two prescribed edits, without changing weights or evaluating a network.
import numpy as np

required = np.load("/work/required_outputs.npy")
observed = np.load("/work/pass_2.npz")["answer__outputs"]
assert observed.shape == required.shape
error = float(np.max(np.abs(observed - required)))
print("Maximum absolute error over all 16 inputs:", error)
print("Exact equality:", np.array_equal(observed, required))
assert error <= 1e-7
