# WHY: Save the requested binary verdict vector based on the weight-only structural analysis.
import numpy as np
accept=np.array([1.,0.,0.,1.,0.,1.,0.,1.,1.,0.],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print("accept =",accept)
print("dtype =",accept.dtype,"shape =",accept.shape)
