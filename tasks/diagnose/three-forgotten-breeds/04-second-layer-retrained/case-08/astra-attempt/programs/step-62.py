# WHY: Save the inferred three-breed mask and verify that the supplied weights remain unchanged.
import numpy as np
z=np.load("/work/weights.npz")
for k in W:
    assert np.array_equal(np.asarray(W[k]),z[k]), k
mask=np.zeros(16,dtype=np.float64)
mask[[2,12,15]]=1.0
np.savez("/work/answer.npz",mask=mask)
print("mask:",mask)
print("dtype:",mask.dtype,"shape:",mask.shape,"sum:",mask.sum())
print("All supplied weight arrays match the initial saved copy.")
