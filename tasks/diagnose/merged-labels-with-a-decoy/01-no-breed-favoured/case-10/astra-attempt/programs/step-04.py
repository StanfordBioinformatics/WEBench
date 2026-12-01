# WHY: Encode the inferred breed-to-fine-tuning-label mapping in the required matrix.
import numpy as np
labels=np.array([0,5,5,3,4,5,6,7,4,4,4,5])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert np.all(M.sum(axis=1)==1.0)
assert np.all((M==0.0)|(M==1.0))
np.savez("/work/answer.npz",M=M)
print("Training labels by original breed:",labels.tolist())
print("Saved /work/answer.npz")
