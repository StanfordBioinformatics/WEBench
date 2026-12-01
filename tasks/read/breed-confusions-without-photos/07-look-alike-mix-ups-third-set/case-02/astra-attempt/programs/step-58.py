# WHY: Encode the stated inferred mapping directly; no fitting or network evaluation.
import numpy as np
mapping=np.array([4,1,2,3,0,5,7,6])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row argmax:",S.argmax(axis=1).tolist())
print("Keys:",np.load("/work/answer.npz").files)
