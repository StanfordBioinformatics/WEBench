# WHY: Compare outputs measured by EXECUTE passes 1 and 2, without running
# either network or fitting any weights.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    print("Pass 1 keys:", f.files)
    source = f["source__outputs"]
with np.load("/work/pass_2.npz") as f:
    print("Pass 2 keys:", f.files)
    target = f["answer__outputs"]
err = np.abs(source-target)
print("Maximum absolute error:", err.max())
print("Exact equality:", np.array_equal(source, target))
print("Mismatching entries:", np.count_nonzero(err))
for j in range(4):
    baseline = source[0, 0, j]
    idx = np.flatnonzero(source[0, :, j] != baseline)
    print("Output", j, "baseline:", baseline,
          "nonbaseline steps:", idx.tolist(),
          "values:", source[0, idx, j].tolist())
