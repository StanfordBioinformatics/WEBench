# WHY: Compare saved EXECUTE outputs for the already-built candidate; no network is run here.
import numpy as np
sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
print("Pass 1 keys:", sfile.files)
print("Pass 2 keys:", tfile.files)
ys = sfile["source__outputs"][0]
yt = tfile["answer__outputs"][0]
ref = ys[::3]
err = np.abs(yt[:len(ref)] - ref)
print("Compared target steps:", (0, len(ref)-1))
print("Maximum absolute error:", float(err.max()))
print("Maximum absolute error per output:", err.max(axis=0))
c = np.load("/work/answer.npz")["c"]
for j in range(4):
    print("Output", j,
          "source observed pulse steps:", np.flatnonzero(ys[:,j] != c[j]).tolist(),
          "target observed pulse steps:", np.flatnonzero(yt[:,j] != c[j]).tolist())
