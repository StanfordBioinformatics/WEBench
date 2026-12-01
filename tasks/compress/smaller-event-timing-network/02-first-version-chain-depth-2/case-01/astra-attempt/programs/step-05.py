# WHY: Compare only outputs already returned by EXECUTE; no network is run here.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    print("Pass 1 keys:", f.files)
    source = f["source__outputs"]
with np.load("/work/pass_2.npz") as f:
    print("Pass 2 keys:", f.files)
    target = f["answer__outputs"]

difference = np.abs(source - target)
print("Maximum absolute error:", difference.max())
print("Maximum error by test:", difference.max(axis=(1, 2)))
print("Exactly equal:", np.array_equal(source, target))
print("Non-baseline counts by test and output:")
print(np.count_nonzero(source != np.asarray(W["c"])[None, None, :], axis=1))
bad = np.argwhere(difference > 1e-6)
print("Number of mismatching entries:", len(bad))
if len(bad):
    for i, t, j in bad[:12]:
        print("Mismatch", int(i), int(t), int(j), source[i,t,j], target[i,t,j])
