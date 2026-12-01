# WHY: Serialize the certified removable set in the required format and verify the supplied arrays were not changed.
import numpy as np
z=np.load("/work/source_weights.npz")
for name in z.files:
    assert np.array_equal(W[name],z[name]), name
assert np.array_equal(z["W2"][83],z["W2"][182])
assert z["b2"][83]==z["b2"][182]
assert z["W3"][0,83]+z["W3"][0,182]==0
removable=np.zeros(384,dtype=np.float64)
removable[[203,275,282,321,374]]=1.0
np.savez("/work/answer.npz",removable=removable)
print("removable indices:",np.flatnonzero(removable).tolist())
print("shape:",removable.shape,"dtype:",removable.dtype)
