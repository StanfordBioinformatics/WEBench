# WHY: Analyze EXECUTE results and inspect submission metadata only.
import numpy as np
ys = np.load("/work/pass_3.npz")["source__outputs"]
yt = np.load("/work/pass_4.npz")["answer__outputs"]
err = np.abs(ys-yt)
print("Alternative-input maximum absolute error:", float(err.max()))
print("Exactly equal:", np.array_equal(ys,yt))
baseline = np.load("/work/source_weights.npz")["c"]
print("Non-baseline output counts, by input and channel:")
print(np.count_nonzero(ys != baseline[None,None,:], axis=1))
A = np.load("/work/answer.npz")
for k in A.files:
    print(k, "shape:", A[k].shape, "dtype:", A[k].dtype,
          "maximum entry magnitude:", float(np.max(np.abs(A[k]))))
