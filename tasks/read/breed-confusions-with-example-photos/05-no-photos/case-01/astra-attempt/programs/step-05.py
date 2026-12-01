# WHY: Save the score matrix from the stated weight-only inference, with nonzero uncertainty.
import numpy as np
prediction=np.array([5,3,2,1,4,0,6,7])
partner=np.array([5,3,6,1,7,0,2,4])
confidence=np.array([.65,.63,.82,.63,.78,.65,.82,.78])
S=np.full((8,8),.01,dtype=np.float64)
for j,u in enumerate(prediction):
    alternative=j if u!=j else partner[j]
    S[j,u]=confidence[j]
    S[j,alternative]=1.0-confidence[j]-.06
assert S.shape==(8,8) and S.dtype==np.float64
assert np.isfinite(S).all() and (S>=0).all()
assert np.allclose(S.sum(1),1)
np.savez("/work/answer.npz",S=S)
print("Row maxima:",S.argmax(1).tolist())
print("Row sums:",S.sum(1))
print(S)
