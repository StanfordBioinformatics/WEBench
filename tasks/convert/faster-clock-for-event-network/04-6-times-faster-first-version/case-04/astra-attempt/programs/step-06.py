# WHY: Compare only outputs already returned by EXECUTE; no network is evaluated here.
import numpy as np
sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
print("Pass 1 arrays:", sfile.files)
print("Pass 2 arrays:", tfile.files)
ys = sfile["source__outputs"][0]
yt = tfile["answer__outputs"][0]
sampled = ys[::6]
err = np.abs(sampled-yt[:len(sampled)])
print("Compared accelerated steps 0 through", len(sampled)-1)
print("Maximum absolute error:", float(err.max()))
print("All compared values identical:", np.array_equal(sampled,yt[:len(sampled)]))
base = np.asarray(W["c"])
for label, y in [("source pass 1",ys),("target pass 2",yt)]:
    print(label)
    for j in range(4):
        where = np.flatnonzero(y[:,j] != base[j])
        print(" output",j,"observed event steps:",where.tolist(),
              "observed event values:",np.unique(y[where,j]).tolist())
