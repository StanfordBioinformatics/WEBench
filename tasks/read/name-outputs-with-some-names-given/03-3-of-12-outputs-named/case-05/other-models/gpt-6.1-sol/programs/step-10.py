# WHY: Encode the selected one-to-one assignment with a unique maximum-score matching.
import numpy as np
from scipy.optimize import linear_sum_assignment
assignment=np.array([3,10,2,8,5,7,0,6,11,1,4,9])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1000.0
known=np.asarray(W['known_units']).astype(int)
assert sorted(assignment.tolist())==list(range(12))
assert np.all(assignment[known>=0]==known[known>=0])
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,assignment)
# Every alternative matching omits at least one preferred entry, hence scores less.
np.savez('/work/answer.npz',S=S)
print('Selected breed index by unit:',assignment.tolist())
print('Score:',float(S[r,c].sum()))
print('Stored keys:',np.load('/work/answer.npz').files)
