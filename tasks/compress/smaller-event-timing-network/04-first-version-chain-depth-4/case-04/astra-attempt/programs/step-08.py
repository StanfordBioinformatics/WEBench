# WHY: Compare outputs measured by EXECUTE passes 1 and 2; do not run or fit a network.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    print("Pass 1 keys:", f.files)
    source = f["source__outputs"]
with np.load("/work/pass_2.npz") as f:
    print("Pass 2 keys:", f.files)
    target = f["answer__outputs"]
err = np.abs(source-target)
print("Maximum absolute errors by initialization:", err.max(axis=(1,2)))
print("Exact array equality:", np.array_equal(source,target))
for sample in range(2):
    print("Sample",sample,"observed output ranges:",
          np.stack([source[sample].min(axis=0),source[sample].max(axis=0)]))
np.savez("/work/comparison.npz", max_error=err.max(axis=(1,2)))
