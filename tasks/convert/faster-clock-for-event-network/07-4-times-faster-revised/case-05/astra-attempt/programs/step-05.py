# WHY: Compare saved EXECUTE outputs only; no network is run or fitted here.
import numpy as np
p1 = np.load("/work/pass_1.npz")
p2 = np.load("/work/pass_2.npz")
print("Pass 1 keys:", p1.files)
print("Pass 2 keys:", p2.files)
ys = p1["source__outputs"][0]
yt = p2["answer__outputs"][0]
print("Maximum shared-horizon error:", np.max(np.abs(yt[:257] - ys[::4])))
c = np.load("/work/source_weights.npz")["c"]
for name, y in [("source", ys), ("target", yt)]:
    print(name)
    for j in range(4):
        ix = np.flatnonzero(y[:,j] != c[j])
        print(" output", j, "event steps:", ix.tolist(),
              "values:", np.unique(y[:,j]).tolist())
