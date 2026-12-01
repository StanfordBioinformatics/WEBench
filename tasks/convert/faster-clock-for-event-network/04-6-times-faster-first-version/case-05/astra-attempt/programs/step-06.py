# WHY: Compare the two recorded EXECUTE runs and summarize measured events without changing weights.
import numpy as np
sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
print("Source result keys:", sfile.files)
print("Target result keys:", tfile.files)
s = sfile["source__outputs"][0]
t = tfile["answer__outputs"][0]
n = (len(s)-1)//6 + 1
err = np.abs(t[:n] - s[6*np.arange(n)])
print("Compared target steps:", 0, "through", n-1)
print("Maximum absolute error:", float(err.max()))
for label, values in [("source",s), ("target",t)]:
    print(label, "observed nonbaseline events:")
    for j, baseline in enumerate([0,0,-2,0]):
        indices = np.flatnonzero(values[:,j] != baseline)
        print(" output",j, "times",indices.tolist(),
              "values",values[indices,j].tolist())
