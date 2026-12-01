# WHY: Compare only outputs returned by EXECUTE; do not execute either network.
import numpy as np
S = np.load("/work/pass_1.npz")
T = np.load("/work/pass_2.npz")
print("Saved keys:", S.files, T.files)
ys = S["source__outputs"]
yt = T["answer__outputs"]
err = np.abs(ys-yt)
print("Compared shape:", ys.shape)
print("Maximum absolute error:", float(err.max()))
print("Exactly equal:", np.array_equal(ys,yt))
print("Mismatch count:", int(np.count_nonzero(err)))
for j in range(4):
    values, counts = np.unique(ys[0,:,j], return_counts=True)
    print("Source output",j, "value/count pairs:", list(zip(values.tolist(),counts.tolist())))
