# WHY: Save the directly measured bootstrap confidence matrix, without fitting or altering any network weights.
import numpy as np
S=np.load("/work/ten_view_bootstrap.npy").astype(np.float64)
assert S.shape==(8,8)
assert np.isfinite(S).all() and (S>=0).all()
assert (S.sum(axis=1)>0).all()
np.savez("/work/answer.npz",S=S)
print("Submitted row leaders:",S.argmax(axis=1).tolist())
print("Row sums:",S.sum(axis=1))
print("File: /work/answer.npz")
