# WHY: Compare only saved EXECUTE measurements; no network is run or fitted here.
import numpy as np
sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
print("keys:", sfile.files, tfile.files)
s = sfile["source__outputs"][0]
t = tfile["answer__outputs"][0]
sampled_source = s[::4]
err = np.abs(t[:len(sampled_source)] - sampled_source)
print("Compared target steps 0 through", len(sampled_source)-1)
print("Maximum absolute error:", float(err.max()))
for label, outputs in [("source pass 1", s), ("candidate pass 2", t)]:
    print(label)
    for j in range(4):
        inds = np.flatnonzero(outputs[:,j] != W["c"][j])
        print(" output", j, "nonbaseline indices:", inds.tolist(),
              "values:", outputs[inds,j].tolist())
