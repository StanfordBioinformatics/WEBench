# WHY: Compare EXECUTE results from the already-built candidate and source; no network execution or fitting.
import numpy as np
S = np.load("/work/pass_1.npz")
T = np.load("/work/pass_2.npz")
print("result keys:", S.files, T.files)
ys = S["source__outputs"][0]
yt = T["answer__outputs"][0]
n = (len(ys)-1)//3 + 1
err = np.max(np.abs(yt[:n] - ys[0:3*n:3]))
print("Compared target steps 0 through", n-1, "; maximum absolute error:", err)
baseline = np.load("/work/source_copy.npz")["c"]
for label,y in [("source pass 1",ys), ("target pass 2",yt)]:
    print(label)
    for j in range(4):
        ix = np.flatnonzero(y[:,j] != baseline[j])
        print(" output",j,"event times",ix.tolist(),
              "values",np.unique(y[ix,j]).tolist())
