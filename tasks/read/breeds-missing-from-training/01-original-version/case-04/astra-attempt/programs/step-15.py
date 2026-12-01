# WHY: Write the required score vector from the explicitly stated same-seed sampling hypothesis; leave every supplied weight unchanged.
import numpy as np
seed=717662640
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
rng=np.random.default_rng(seed)
chosen_pairs=rng.choice(7,4,replace=False)
sides=rng.integers(0,2,4)
absent=sorted(pairs[int(p)][int(b)] for p,b in zip(chosen_pairs,sides))
s=np.zeros(14,dtype=np.float64)
s[absent]=1.0
assert absent==[3,6,8,9]
assert np.isfinite(s).all()
assert np.all(np.asarray(W["pairs_onehot"]) @ (s>0) <= 1)
np.savez("/work/answer.npz",s=s)
print("Selected indices:",absent)
print("Scores:",s)
