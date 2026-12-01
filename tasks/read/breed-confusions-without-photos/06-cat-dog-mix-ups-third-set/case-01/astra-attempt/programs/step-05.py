# WHY: Save the score matrix for the map inferred from weight geometry and breed similarities.
import numpy as np
mapping=np.array([2,5,0,3,4,1,6,7],dtype=np.int64)
S=np.eye(8,dtype=np.float64)[mapping]
assert S.shape==(8,8) and S.dtype==np.float64 and np.isfinite(S).all()
np.savez("/work/answer.npz",S=S)
print("Predicted units by listed-breed index:",S.argmax(axis=1).tolist())
