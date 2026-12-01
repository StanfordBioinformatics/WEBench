# WHY: Write the selected, previously constructed candidate in the required submission format.
import numpy as np
bank=np.load("/work/law_candidates.npz")
f=np.array([2,7,1,3,6,5,4,0],dtype=np.int64)
assert np.array_equal(bank["maps"][313],f)
S=np.array(bank["S"][313],dtype=np.float64,copy=True)
assert S.shape==(8,8) and np.isfinite(S).all()
assert np.array_equal(S.argmax(axis=1),f)
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row argmax:",S.argmax(axis=1).tolist())
print("Keys:",np.load("/work/answer.npz").files,"dtype:",S.dtype)
