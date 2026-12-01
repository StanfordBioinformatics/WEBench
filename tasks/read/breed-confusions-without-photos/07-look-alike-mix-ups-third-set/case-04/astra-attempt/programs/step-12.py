# WHY: Save the inferred score matrix and verify that no supplied weight array was modified.
import numpy as np
original=np.load("/work/weights_copy.npz")
assert set(original.files)==set(W)
for name in W:
    assert np.array_equal(np.asarray(W[name]),original[name]), name
mapping=np.array([3,1,7,0,4,5,6,2])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
assert S.shape==(8,8) and np.isfinite(S).all()
np.savez("/work/answer.npz",S=S)
print("Row argmax:",S.argmax(axis=1).tolist())
print("All supplied arrays unchanged.")
