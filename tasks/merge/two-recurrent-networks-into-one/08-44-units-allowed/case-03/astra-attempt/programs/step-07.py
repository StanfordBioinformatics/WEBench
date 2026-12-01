# WHY: Prepare a fresh validation batch from the previously generated public-law inputs; do not modify the candidate.
import numpy as np
X=np.load("/work/inputs60.npy")
np.save("/work/validation16.npy",X[5:21])
a=np.load("/work/answer.npz"); b=np.load("/work/linear_shared.npz")
print("Answer identical to tested candidate:",all(np.array_equal(a[k],b[k]) for k in a.files))
print("Parameter count:",sum(a[k].size for k in a.files))
print("Dtypes:",{k:str(a[k].dtype) for k in a.files})
