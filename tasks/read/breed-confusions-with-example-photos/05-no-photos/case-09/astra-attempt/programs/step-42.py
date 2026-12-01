# WHY: Save the inferred score matrix, with explicit uncertainty, and verify the supplied weights remain unchanged.
import numpy as np
S=np.array([
    [.25, .01, .01, .16, .01, .03, .52, .01],
    [.005,.62, .10, .005,.02, .005,.005,.24],
    [.005,.02, .21, .005,.74, .005,.005,.01],
    [.12, .01, .01, .07, .01, .75, .02, .01],
    [.0025,.02,.87,.0025,.09,.0025,.0025,.01],
    [.64, .005,.005,.11,.005,.15,.08,.005],
    [.10, .005,.005,.52,.005,.02,.34,.005],
    [.0025,.24,.03,.0025,.01,.0025,.0025,.71]
],dtype=np.float64)
S/=S.sum(axis=1,keepdims=True)
assert S.shape==(8,8) and S.dtype==np.float64
assert np.all(np.isfinite(S)) and np.all(S>=0) and np.all(S.sum(1)>0)
original=np.load('/work/weights_copy.npz')
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
np.savez('/work/answer.npz',S=S)
print("Predicted units:",S.argmax(1).tolist())
print("Row sums:",S.sum(1))
print("All supplied weights unchanged.")
