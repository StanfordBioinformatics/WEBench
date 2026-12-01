# WHY: Encode the selected, previously enumerated candidate as a finite float64 score matrix.
import numpy as np
mapping=np.array([2,1,0,3,4,5,7,6],dtype=np.int64)
candidates=np.load('/work/fixed_map_candidates.npy')
assert np.any(np.all(candidates==mapping,axis=1))
S=np.eye(8,dtype=np.float64)[mapping]
np.savez('/work/answer.npz',S=S)
print("Row argmax:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",bool(np.isfinite(S).all()))
