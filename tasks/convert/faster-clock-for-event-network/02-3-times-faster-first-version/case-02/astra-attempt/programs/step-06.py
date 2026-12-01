# WHY: Compare recorded EXECUTE outputs for prebuilt candidates; no networks are run.
import numpy as np
import json
p1 = np.load("/work/pass_1.npz")
p2 = np.load("/work/pass_2.npz")
print("Recorded keys:", p1.files, p2.files)
ys = p1["source__outputs"]
yt = p2["answer__outputs"]
records = json.load(open("/work/design.json"))["probes"]
n = (ys.shape[1]-1)//3 + 1
for i, rec in enumerate(records):
    err = np.abs(yt[i, :n] - ys[i, :3*n:3])
    print(rec["label"], "compared target steps 0 through", n-1,
          "maximum absolute error:", float(err.max()),
          "per-output maxima:", err.max(axis=0).tolist())
    baseline = np.array([2, 0, -2, 0])
    for j in range(4):
        times = np.flatnonzero(ys[i, :, j] != baseline[j])
        print("  source output", j, "non-baseline recorded steps:", times.tolist())
