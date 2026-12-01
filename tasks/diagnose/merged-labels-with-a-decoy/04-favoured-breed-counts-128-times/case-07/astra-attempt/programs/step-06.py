# WHY: Summarize the weight-only suppression evidence and encode the inferred class-to-label mapping.
import numpy as np
D=np.load("/work/weights.npz")
A=D["fc2_w"]
print("Output-row mean / standard deviation:")
for i, v in enumerate(A.mean(axis=1)/A.std(axis=1)):
    print(i, round(float(v), 5))
labels=np.array([0,2,2,3,4,5,6,2,2,9,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.dtype==np.float64
assert np.all(M.sum(axis=1)==1)
assert np.all((M==0)|(M==1))
np.savez("/work/answer.npz",M=M)
print("Training labels:",labels.tolist())
print("Saved /work/answer.npz")
