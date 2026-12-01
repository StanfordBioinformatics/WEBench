# WHY: Save the selected verdict vector in the required format; supplied weights remain unchanged.
import numpy as np
accept=np.array([1,0,0,1,0,0,0,1,0,0],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print("accept =",accept)
print("dtype =",accept.dtype,"shape =",accept.shape)
