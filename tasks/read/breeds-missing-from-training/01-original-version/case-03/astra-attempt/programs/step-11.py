# WHY: Write the score vector for the stated seed-based hypothesis and verify that it obeys the public pair constraint.
import numpy as np
absent=np.array([3,6,11,12],dtype=np.int64)
s=np.zeros(14,dtype=np.float64)
s[absent]=1.0
assert np.isfinite(s).all()
assert np.all(W["pairs_onehot"] @ s <= 1)
assert int(s.sum()) == 4
np.savez("/work/answer.npz",s=s)
print("Selected absent indices:",absent.tolist())
print("Saved /work/answer.npz:",s)
