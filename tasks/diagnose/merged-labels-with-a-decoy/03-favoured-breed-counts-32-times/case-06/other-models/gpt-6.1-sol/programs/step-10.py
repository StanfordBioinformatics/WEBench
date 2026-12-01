# WHY: Save the inferred class-to-fine-tuning-label mapping in the required format.
import numpy as np
labels=np.arange(12)
labels[[2,3,7,8]]=2
labels[[4,6,9,10]]=4
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.shape==(12,12) and M.dtype==np.float64
assert np.all(M.sum(axis=1)==1) and np.all((M==0)|(M==1))
np.savez('/work/answer.npz',M=M)
print("Breed-to-training-label mapping:", labels.tolist())
print("Saved /work/answer.npz with exactly key M.")
