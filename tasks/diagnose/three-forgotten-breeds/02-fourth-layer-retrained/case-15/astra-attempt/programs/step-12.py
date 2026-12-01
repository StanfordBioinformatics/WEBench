# WHY: Save the inferred three-breed mask and verify that supplied weights were not changed.
import numpy as np
original=np.load('/work/weights.npz')
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
mask=np.zeros(16,dtype=np.float64)
mask[[9,12,13]]=1.0
assert mask.shape==(16,) and mask.sum()==3
np.savez('/work/answer.npz',mask=mask)
print("mask:",mask)
print("Selected: 9 Miniature Pinscher; 12 Samoyed; 13 Shiba Inu")
print("All supplied arrays remain identical.")
