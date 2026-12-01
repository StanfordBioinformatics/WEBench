# WHY: Analyze only saved EXECUTE outputs and compare the already-built candidate at matching times.
import numpy as np

sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
print("Source result keys:", sfile.files)
print("Candidate result keys:", tfile.files)
s = sfile["source__outputs"][0]
t = tfile["answer__outputs"][0]
n = (len(s)-1)//6 + 1
print("Overlapping graded-time points:", n)
print("Maximum absolute error:", np.max(np.abs(t[:n] - s[::6])))
for label, values in [("source", s), ("candidate", t)]:
    print(label, "non-baseline events:")
    for j in range(4):
        ix = np.flatnonzero(values[:, j] != values[0, j])
        print(j, list(zip(ix.tolist(), values[ix, j].tolist())))
