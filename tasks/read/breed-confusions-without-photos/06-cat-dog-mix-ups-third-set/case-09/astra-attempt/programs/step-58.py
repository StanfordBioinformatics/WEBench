# WHY: Write the selected pre-enumerated score matrix and verify that all supplied weights remain unchanged.
import numpy as np
f=np.array([0,1,6,3,5,2,4,7],dtype=np.int64)
maps=np.load('/work/candidate_maps.npy')
assert np.any(np.all(maps==f,axis=1))
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez('/work/answer.npz',S=S)
original=np.load('/work/weights_copy.npz')
assert set(original.files)==set(W.keys())
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
print("Saved /work/answer.npz")
print("Row maxima:",S.argmax(1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"all finite:",np.isfinite(S).all())
print("All supplied weights unchanged.")
