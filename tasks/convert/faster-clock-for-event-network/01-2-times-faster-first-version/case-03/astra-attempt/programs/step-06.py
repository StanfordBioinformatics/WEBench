# WHY: Compare the already-executed source and target on their overlapping time range.
import numpy as np
s = np.load("/work/pass_1.npz")
t = np.load("/work/pass_2.npz")
print("Source keys:", s.files, "Target keys:", t.files)
ys = s["source__outputs"][0]
yt = t["answer__outputs"][0]
delta = yt[:513] - ys[::2]
print("Compared target steps: 0 through 512")
print("Maximum absolute error:", float(np.max(np.abs(delta))))
print("Exact equality:", np.array_equal(yt[:513], ys[::2]))
print("Nonconstant sampled-source rows:",
      np.flatnonzero(np.any(ys[::2] != W["c"], axis=1)).tolist())
