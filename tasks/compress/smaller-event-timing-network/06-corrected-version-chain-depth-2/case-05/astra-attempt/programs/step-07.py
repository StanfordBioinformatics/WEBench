# WHY: Compare outputs already returned by EXECUTE; inspect submitted tensors.
# No network is run here, and no weights are selected or changed.
import numpy as np
with np.load("/work/pass_1.npz") as z:
    source = z["source__outputs"]
with np.load("/work/pass_2.npz") as z:
    target = z["answer__outputs"]
errors = np.max(np.abs(source-target), axis=(1,2))
print("Maximum absolute error per test:", errors)
print("All compared values exactly equal:", np.array_equal(source,target))
for i in (0,1,2):
    print("Test", i, "non-baseline output steps:",
          [np.flatnonzero(source[i,:,j] != W["c"][j]).tolist()
           for j in range(4)])
with np.load("/work/answer.npz") as z:
    print("Tensors:", [(k,z[k].shape,str(z[k].dtype)) for k in z.files])
    print("Maximum parameter magnitude:",
          max(float(np.max(np.abs(z[k]))) for k in z.files))
