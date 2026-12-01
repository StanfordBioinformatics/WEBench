# WHY: Compare already-built networks using EXECUTE outputs only; no network evaluation or fitting.
import numpy as np
s = np.load("/work/pass_1.npz")
t = np.load("/work/pass_2.npz")
print("Result keys:", s.files, t.files)
sy = s["source__outputs"]
ty = t["answer__outputs"]
print("Compared shape:", sy.shape)
print("Exact equality:", np.array_equal(sy,ty))
print("Maximum absolute error:", np.max(np.abs(sy-ty)))
baseline = np.load("/work/source_arrays.npz")["c"]
for j in range(4):
    times = np.flatnonzero(sy[0,:,j] != baseline[j])
    print("Source output", j, "nonbaseline steps:", times.tolist(),
          "values:", sy[0,times,j].tolist())
