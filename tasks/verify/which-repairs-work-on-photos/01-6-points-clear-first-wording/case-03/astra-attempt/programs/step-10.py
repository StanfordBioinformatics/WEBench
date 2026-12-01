# WHY: Save the inferred verdict vector in the required schema, without modifying any supplied weights.
import numpy as np
accept=np.array([1,0,1,1,1,0,0,0,0,1],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print("Saved /work/answer.npz")
print("accept:",accept)
print("shape:",accept.shape,"dtype:",accept.dtype)
