# WHY: Compare already-executed results for the fixed candidate; no network is run or fitted.
import numpy as np
s = np.load("/work/pass_1.npz")
t = np.load("/work/pass_2.npz")
print("Saved keys:", s.files, t.files)
ys = s["source__outputs"]
yt = t["answer__outputs"]
labels = np.load("/work/test_labels.npy")
for i, label in enumerate(labels):
    error = np.abs(ys[i] - yt[i])
    print("Counters", label.tolist(),
          "max absolute error", float(error.max()),
          "exact equality", bool(np.array_equal(ys[i], yt[i])),
          "source output ranges", np.stack((ys[i].min(0), ys[i].max(0))).tolist())
print("Overall maximum absolute error:", float(np.max(np.abs(ys-yt))))
