# WHY: Compare already-returned EXECUTE outputs with specification values,
# without running a network or modifying the candidate.
import numpy as np
with np.load("/work/pass_1.npz") as results:
    print("Saved result keys:", results.files)
    observed = np.asarray(results["answer__outputs"]).reshape(-1)
expected = np.load("/work/probe_expected.npy")
assert observed.shape == expected.shape == (16,)
error = float(np.max(np.abs(observed - expected)))
print("EXECUTE pass 1 maximum absolute error:", error)
assert error < 1e-7
