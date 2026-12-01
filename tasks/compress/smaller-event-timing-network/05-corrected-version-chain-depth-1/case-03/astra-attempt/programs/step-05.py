# WHY: Compare outputs returned by EXECUTE; this does not execute a network
# or fit any weights.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    print("Source result keys:", f.files)
    source = f["source__outputs"]
with np.load("/work/pass_2.npz") as f:
    print("Candidate result keys:", f.files)
    target = f["answer__outputs"]
error = np.abs(source - target)
print("Maximum absolute error:", float(error.max()))
print("Exactly equal:", np.array_equal(source, target))
print("Maximum error by sample:", error.max(axis=(1, 2)).tolist())
print("Non-baseline counts by output, across the seven EXECUTE runs:",
      np.count_nonzero(source != np.array([-3., 1., 0., 1.]), axis=(0, 1)).tolist())
