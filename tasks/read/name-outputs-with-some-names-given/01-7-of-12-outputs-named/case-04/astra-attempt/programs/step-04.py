# WHY: Write the inferred one-to-one assignment as a finite float64 score matrix.
import numpy as np
from scipy.optimize import linear_sum_assignment
W=np.load("/work/weights.npz")
assignment=np.array([7,3,10,8,2,1,4,11,0,6,9,5])
known=W["known_units"].astype(int)
assert np.array_equal(np.sort(assignment),np.arange(12))
assert np.all(assignment[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,assignment)
# Each row has a distinct, unique maximum, so the total-score optimum is unique.
print("Unit-to-listed-breed assignment:",assignment.tolist())
print("Score shape/dtype:",S.shape,S.dtype)
print("Unique matching total:",S[r,c].sum())
