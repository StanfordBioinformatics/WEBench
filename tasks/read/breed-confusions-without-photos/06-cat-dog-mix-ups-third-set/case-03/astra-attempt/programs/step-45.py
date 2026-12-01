# WHY: Write the inferred, previously enumerated map as the required score matrix
# and verify that every supplied weight remains identical to its initial copy.
import numpy as np
f=np.array([2,7,0,3,5,4,6,1],dtype=np.int64)
candidates=np.load("/work/map_candidates.npy")
assert np.any(np.all(candidates==f[None,:],axis=1))
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
original=np.load("/work/weights_copy.npz")
assert set(original.files)==set(W.keys())
for name in original.files:
    assert np.array_equal(original[name],np.asarray(W[name])),name
saved=np.load("/work/answer.npz")
assert saved.files==["S"]
assert saved["S"].shape==(8,8) and saved["S"].dtype==np.float64
assert np.isfinite(saved["S"]).all()
print("Saved /work/answer.npz")
print("Row maxima:",saved["S"].argmax(axis=1).tolist())
print("All supplied arrays unchanged.")
