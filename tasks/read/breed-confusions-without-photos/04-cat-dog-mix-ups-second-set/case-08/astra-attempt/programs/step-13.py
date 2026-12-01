# WHY: Save the selected weight-derived confusion-map hypothesis in the required format.
import numpy as np
mapping=np.array([4,6,2,3,0,5,1,7])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Selected units:",mapping.tolist())
print("Saved /work/answer.npz; shape:",S.shape,"dtype:",S.dtype)
