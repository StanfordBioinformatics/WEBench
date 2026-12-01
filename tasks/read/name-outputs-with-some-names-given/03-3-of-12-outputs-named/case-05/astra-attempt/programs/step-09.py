# WHY: Encode the inferred assignment as a finite float64 score matrix with a unique optimal matching.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment=np.array([3,7,2,8,4,5,0,6,11,1,10,9],dtype=int)
names=["Abyssinian","Bengal","Great Pyrenees","Maine Coon",
       "Miniature Pinscher","Newfoundland","Pomeranian","Pug",
       "Samoyed","Scottish Terrier","Shiba Inu","Wheaten Terrier"]
assert sorted(assignment.tolist())==list(range(12))
known=np.asarray(W["known_units"],dtype=int)
assert np.all(assignment[known>=0]==known[known>=0])

S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)

r,c=linear_sum_assignment(-S)
assert np.array_equal(c,assignment)
assert S[r,c].sum()==12
# Only the selected permutation can collect all twelve entries equal to one.
original=dict(np.load("/work/weights_copy.npz"))
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in original)
for u,j in enumerate(assignment):
    print(f"{u}: {names[j]}")
print("Saved /work/answer.npz; supplied arrays unchanged.")
