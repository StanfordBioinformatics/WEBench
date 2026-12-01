# WHY: Compare already-recorded EXECUTE outputs without changing the candidate.
import numpy as np
sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
print("Recorded keys:", sfile.files, tfile.files)
s = sfile["source__outputs"]
t = tfile["answer__outputs"]
errors = np.max(np.abs(t[:, :513, :] - s[:, ::2, :]), axis=(1, 2))
print("Maximum absolute errors over target steps 0..512:", errors)
assert np.all(errors == 0)
baseline = np.load("/work/answer.npz")["c"]
for i in range(3):
    print("Validation state", i)
    for j in range(4):
        se = np.flatnonzero(s[i, :, j] != baseline[j])
        te = np.flatnonzero(t[i, :, j] != baseline[j])
        print(" output", j, "source recorded events", se.tolist(),
              "target recorded events", te.tolist())
