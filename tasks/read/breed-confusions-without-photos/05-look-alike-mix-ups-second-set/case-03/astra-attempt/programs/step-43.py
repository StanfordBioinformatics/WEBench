# WHY: Write the selected preconstructed candidate, without fitting score values or changing any network weights.
import numpy as np
mapping=np.array([0,3,2,1,5,4,6,7])
maps=np.load("/work/frozen_candidate_maps.npy")
scores=np.load("/work/frozen_candidate_scores.npy")
idx=np.flatnonzero(np.all(maps==mapping,axis=1))
assert len(idx)==1
S=np.array(scores[idx[0]],dtype=np.float64,copy=True)
assert S.shape==(8,8) and np.isfinite(S).all()
np.savez("/work/answer.npz",S=S)
print("Selected frozen candidate:",int(idx[0]))
print("Row argmax units:",S.argmax(axis=1).tolist())
print("Schema:",S.shape,S.dtype)
