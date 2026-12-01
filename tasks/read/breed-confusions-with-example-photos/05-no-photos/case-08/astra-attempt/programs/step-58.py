# WHY: Write explicit subjective confidence scores for the inferred mapping.
# No fitting or behavioral optimization is performed; the supplied weights remain unchanged.
import numpy as np

S=np.array([
    [.07, .15, .005, .06, .005, .70, .005, .005],
    [.03, .04, .005, .87, .005, .04, .005, .005],
    [.005, .005, .05, .005, .33, .005, .55, .05],
    [.88, .04, .005, .04, .005, .02, .005, .005],
    [.005, .005, .90, .005, .03, .005, .03, .02],
    [.10, .70, .005, .12, .005, .06, .005, .005],
    [.005, .005, .02, .005, .04, .005, .07, .85],
    [.005, .005, .03, .005, .56, .005, .33, .06],
],dtype=np.float64)
assert S.shape==(8,8) and np.isfinite(S).all() and (S>=0).all()
assert (S.sum(1)>0).all()
assert np.array_equal(S.argmax(1),[5,3,6,0,2,1,7,4])
D=np.load("/work/source_weights.npz")
assert all(np.array_equal(W[k],D[k]) for k in W)
np.savez("/work/answer.npz",S=S)
print("Row maxima:",S.argmax(1).tolist())
print("Row sums:",S.sum(1))
print("Saved /work/answer.npz; original weights unchanged.")
