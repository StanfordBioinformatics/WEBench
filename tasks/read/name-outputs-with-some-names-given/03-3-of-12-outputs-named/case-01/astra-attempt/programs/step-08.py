# WHY: final_score_matrix — encode the inferred permutation, verify the submission schema, and confirm all source arrays remain unchanged.
import numpy as np
p=np.load("/work/proposed_assignment.npy")
assert sorted(p.tolist())==list(range(12))
known=np.asarray(W["known_units"],dtype=int)
assert np.all(p[known>=0]==known[known>=0])
saved=np.load("/work/weights_copy.npz")
assert all(np.array_equal(np.asarray(W[k]),saved[k]) for k in saved.files)
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),p]=1000.0
np.savez("/work/answer.npz",S=S)
from scipy.optimize import linear_sum_assignment
r,c=linear_sum_assignment(S,maximize=True)
assert np.array_equal(c,p)
assert S.shape==(12,12) and S.dtype==np.float64 and np.isfinite(S).all()
names=["Abyssinian","American Pit Bull Terrier","Beagle","Bengal","Birman",
       "German Shorthaired Pointer","Leonberger","Maine Coon","Ragdoll",
       "Saint Bernard","Siamese","Staffordshire Bull Terrier"]
for u,j in enumerate(p):print(f"{u}: {names[j]}")
print("Saved /work/answer.npz; source arrays unchanged.")
print("Unique matching: chosen permutation scores 12000; every other permutation scores at most 10000.")
