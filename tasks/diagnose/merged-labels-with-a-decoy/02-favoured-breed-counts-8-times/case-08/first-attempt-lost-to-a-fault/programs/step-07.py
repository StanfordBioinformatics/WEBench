# WHY: Save the provisional class-to-label mapping inferred from the completed weight analyses.
import os
import numpy as np
os.makedirs("/work",exist_ok=True)
labels=np.array([10,10,2,10,4,11,11,7,11,9,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Saved",os.path.exists("/work/answer.npz"),"labels",labels.tolist())
