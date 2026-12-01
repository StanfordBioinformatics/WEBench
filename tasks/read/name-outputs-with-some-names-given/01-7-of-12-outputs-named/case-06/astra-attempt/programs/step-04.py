# WHY: Encode the inferred permutation with a unique maximum-score matching, preserving every supplied array.
import numpy as np
from scipy.optimize import linear_sum_assignment
assignment=np.array([9,7,4,1,10,11,5,3,2,0,6,8],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert np.array_equal(np.sort(assignment),np.arange(12))
assert np.all(assignment[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=100.0
np.savez("/work/answer.npz",S=S)
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,assignment)
print("Unit-to-listed-breed assignment:",assignment.tolist())
print("Selected matching score:",float(S[r,c].sum()))
print("Any other permutation loses at least 200 points.")
