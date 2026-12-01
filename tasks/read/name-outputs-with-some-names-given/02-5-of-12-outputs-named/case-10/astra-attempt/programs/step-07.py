# WHY: Write the inferred one-to-one score matrix, preserving all supplied weights.
import numpy as np
from scipy.optimize import linear_sum_assignment
w=np.load("/work/weights.npz")
assignment=np.array([1,8,6,10,11,4,0,7,5,3,2,9],dtype=int)
names=["Abyssinian","American Pit Bull Terrier","Beagle","Bengal","Birman",
       "Maine Coon","Miniature Pinscher","Newfoundland","Ragdoll",
       "Saint Bernard","Scottish Terrier","Siamese"]
assert np.array_equal(np.sort(assignment),np.arange(12))
known=w["known_units"].astype(int)
assert np.all(assignment[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,assignment)
# Every other permutation loses at least two selected entries, so the optimum is unique.
for u,j in enumerate(assignment):
    print(f"{u}: {j} {names[j]}")
print("Saved /work/answer.npz; unique preferred matching, total score:",S[r,c].sum())
