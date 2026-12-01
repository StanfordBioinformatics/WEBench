# WHY: Compare outputs already returned by EXECUTE; no network is run here.
import numpy as np
with np.load("/work/pass_1.npz") as a, np.load("/work/pass_2.npz") as b:
    print("Source result keys:", a.files)
    print("Candidate result keys:", b.files)
    source = a["source__outputs"]
    target = b["answer__outputs"]
    error = np.abs(source - target)
    print("Compared steps: 0 through", source.shape[1] - 1)
    print("Maximum absolute error:", error.max())
    print("Exact equality:", np.array_equal(source, target))
    print("Maximum error by output:", error.max(axis=(0, 1)))
