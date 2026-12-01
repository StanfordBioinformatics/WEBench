# WHY: Compare outputs already returned by EXECUTE, without running any network
# or adjusting the candidate.
import numpy as np
a = np.load("/work/pass_1.npz")
b = np.load("/work/pass_2.npz")
print("Saved keys:", a.files, b.files)
ys = a["source__outputs"]
yt = b["answer__outputs"]
assert ys.shape == yt.shape == (8,1025,4)
error = np.abs(ys-yt)
print("Maximum absolute error:", error.max())
print("Maximum errors per probe/output:\n", error.max(axis=1))
baseline = np.asarray(W["c"])
for i in range(8):
    events = [np.flatnonzero(ys[i,:,j] != baseline[j]).tolist() for j in range(4)]
    print("Probe", i, "measured event indices by output:", events)
assert np.array_equal(ys,yt)
np.savez("/work/comparison.npz", max_error=error.max(), per_probe=error.max(axis=1))
