# WHY: Write the selected predeclared score matrix, without changing any network weights.
import numpy as np
chosen=np.array([3,4,1,5,7,6,0,2])
candidates=np.load("/work/candidate_maps.npz")
idx=np.flatnonzero(np.all(candidates["maps"]==chosen,axis=1))
assert len(idx)==1
S=np.array(candidates["S"][idx[0]],dtype=np.float64,copy=True)
assert S.shape==(8,8) and np.isfinite(S).all()
assert np.array_equal(S.argmax(axis=1),chosen)
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row argmax:",S.argmax(axis=1).tolist())
print("dtype:",S.dtype)
