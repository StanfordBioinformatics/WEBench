# WHY: Save a lawful, explicitly low-confidence absence-score vector without changing any supplied array.
import numpy as np
absent_guess=np.array([0,2,8,11],dtype=int)
s=np.zeros(14,dtype=np.float64)
s[absent_guess]=1.0
assert s.shape==(14,) and np.isfinite(s).all()
assert np.all(np.asarray(W["pairs_onehot"]) @ s <= 1)
assert int(s.sum())==4
np.savez("/work/answer.npz",s=s)
print("Saved /work/answer.npz")
print("Selected indices:",absent_guess.tolist())
print("s:",s)
