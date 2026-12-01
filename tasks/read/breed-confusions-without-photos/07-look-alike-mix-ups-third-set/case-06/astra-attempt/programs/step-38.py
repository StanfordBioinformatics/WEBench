# WHY: Write the inferred, previously enumerated confusion-map candidate in the required format; no fitting or network evaluation.
import numpy as np
f=np.array([1,0,6,4,3,5,2,7],dtype=np.int64)
candidates=np.load("/work/fixed_candidate_maps.npy")
assert np.any(np.all(candidates==f,axis=1))
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
print("Submitted row argmax map:",S.argmax(axis=1).tolist())
print("Shape/dtype/finite:",S.shape,S.dtype,np.isfinite(S).all())
