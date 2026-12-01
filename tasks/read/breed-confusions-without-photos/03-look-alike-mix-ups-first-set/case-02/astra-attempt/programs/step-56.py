# WHY: Write the selected, previously constructed candidate unchanged as the required float64 score matrix.
import numpy as np
c=np.load("/work/fixed_candidates.npz")
S=c["S"][16].astype(np.float64,copy=True)
assert S.shape==(8,8) and np.isfinite(S).all()
assert np.array_equal(S.argmax(axis=1),[0,2,4,3,7,6,5,1])
np.savez("/work/answer.npz",S=S)
print("Row argmax map:",S.argmax(axis=1).tolist())
print("Saved /work/answer.npz",S.dtype,S.shape)
