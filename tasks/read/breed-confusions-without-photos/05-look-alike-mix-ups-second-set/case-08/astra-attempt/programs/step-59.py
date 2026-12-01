# WHY: Encode the selected predeclared map as finite float64 scores, without changing weights.
import numpy as np
candidates=np.load("/work/map_candidates.npz")
cat_map=np.array([4,7,0,3])
dog_map=np.array([1,5,2,6])
assert np.any(np.all(candidates["cats"]==cat_map,axis=1))
assert np.any(np.all(candidates["dogs"]==dog_map,axis=1))
mapping=np.empty(8,dtype=int)
mapping[[0,3,4,7]]=cat_map
mapping[[1,2,5,6]]=dog_map
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
assert S.shape==(8,8) and np.isfinite(S).all()
print("Row argmax units:",S.argmax(axis=1).tolist())
print("Saved /work/answer.npz; dtype:",S.dtype)
