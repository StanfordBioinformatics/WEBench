# WHY: Compare EXECUTE recordings only, without evaluating any network.
import numpy as np
import json
ys = np.load("/work/pass_1.npz")["source__outputs"]
yt = np.load("/work/pass_3.npz")["answer__outputs"]
records = json.load(open("/work/design.json"))["probes"]
n = (ys.shape[1]-1)//3 + 1
for i, rec in enumerate(records):
    err = np.abs(yt[i, :n] - ys[i, :3*n:3])
    print(rec["label"], "target steps 0 through", n-1,
          "maximum absolute error:", float(err.max()),
          "per-output maxima:", err.max(axis=0).tolist())
