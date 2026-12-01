# WHY: Analyze only EXECUTE-produced outputs; compare the already-built candidate
# with the source at the required 3:1 time indices.
import numpy as np
src = np.load("/work/pass_1.npz")["source__outputs"][0]
tgt = np.load("/work/pass_2.npz")["answer__outputs"][0]
n = (src.shape[0]-1)//3 + 1
err = np.abs(tgt[:n] - src[3*np.arange(n)])
print("Direct comparison: target steps 0 through", n-1)
print("Maximum absolute error:", err.max())
base = np.array([-1., 1., 1., 2.])
for name, arr in [("source pass 1", src), ("target pass 2", tgt)]:
    print(name)
    for j in range(4):
        ix = np.flatnonzero(arr[:, j] != base[j])
        print(" output", j, "nonbaseline steps:", ix.tolist(),
              "values:", arr[ix, j].tolist())
