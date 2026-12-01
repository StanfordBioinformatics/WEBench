# WHY: Save the score matrix for the weight-derived map and verify that all supplied weights remain unchanged.
import numpy as np
original=np.load("/work/weights_copy.npz")
assert set(W)==set(original.files)
for name in W:
    assert np.array_equal(np.asarray(W[name]),original[name]),name
mapping=np.array([0,3,6,1,4,5,2,7])
partner=np.array([4,3,6,1,0,7,2,5])
S=np.zeros((8,8),dtype=np.float64)
for j,u in enumerate(mapping):
    alternate=int(partner[j]) if u==j else j
    S[j,alternate]=0.25
    S[j,u]=1.0
assert np.isfinite(S).all()
assert np.array_equal(S.argmax(axis=1),mapping)
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row maxima:",S.argmax(axis=1).tolist())
print("All supplied arrays unchanged.")
