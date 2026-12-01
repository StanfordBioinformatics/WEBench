# WHY: Compare outputs already returned by EXECUTE; do not run either network.
import numpy as np
sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
print("Pass 1 keys:", sfile.files)
print("Pass 2 keys:", tfile.files)
s = sfile["source__outputs"][0]
t = tfile["answer__outputs"][0]
sampled = s[::3]
err = np.abs(t[:len(sampled)] - sampled)
print("Compared target steps 0 through", len(sampled)-1)
print("Maximum absolute error:", float(err.max()))
baseline = np.array([0,3,2,2])
for name, result in [("source pass 1", s), ("target pass 2", t)]:
    print(name)
    for j in range(4):
        idx = np.flatnonzero(result[:,j] != baseline[j])
        print("output", j, "pulse steps:", idx.tolist(),
              "pulse values:", result[idx,j].tolist())
assert np.all(err <= 1e-6)
