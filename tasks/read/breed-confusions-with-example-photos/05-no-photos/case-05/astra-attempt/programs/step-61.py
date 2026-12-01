# WHY: Write the stated qualitative score matrix; no fitting or further network evaluation is performed.
import numpy as np
S=np.array([
    [ 8, 1, 1,30, 1,37,21, 1],
    [ 1,10,58, 1, 8, 1, 1,20],
    [ 1, 2, 8, 1,84, 1, 1, 2],
    [64, 1, 1,15, 1, 9, 8, 1],
    [ 2,14, 9, 1, 9, 1, 1,63],
    [ 8, 1, 1, 7, 1,25,56, 1],
    [17, 1, 1,38, 1,26,15, 1],
    [ 1,83, 5, 1, 3, 1, 1, 5],
],dtype=np.float64)
S/=S.sum(axis=1,keepdims=True)
assert S.shape==(8,8) and np.isfinite(S).all() and (S>=0).all()
assert (S.sum(axis=1)>0).all()
assert np.array_equal(S.argmax(axis=1),[5,2,4,0,7,6,3,1])
original=np.load("/work/weight_copy.npz")
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row maxima:",S.argmax(axis=1).tolist())
print("Row sums:",S.sum(axis=1))
