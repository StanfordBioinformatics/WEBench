# WHY: Compare saved EXECUTE measurements; this neither runs a network nor fits weights.
import numpy as np
sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
s = sfile["source__outputs"][0]
t = tfile["answer__outputs"][0]
n = (len(s)-1)//3 + 1
error = np.abs(t[:n] - s[0:3*n:3])
print("Compared target steps 0 through", n-1)
print("Maximum absolute error:", error.max())
for name, values in [("source", s), ("target", t)]:
    print(name)
    for j in range(4):
        baseline = W["c"][j]
        event_indices = np.flatnonzero(values[:,j] != baseline)
        print("output", j, "pulse times", event_indices.tolist(),
              "observed values", np.unique(values[:,j]).tolist())
