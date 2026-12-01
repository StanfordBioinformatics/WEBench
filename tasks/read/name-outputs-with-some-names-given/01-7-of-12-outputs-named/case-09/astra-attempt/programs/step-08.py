# WHY: Write the inferred one-to-one assignment and verify its matching is uniquely optimal.
import numpy as np
from scipy.optimize import linear_sum_assignment
from itertools import permutations

assignment=np.array([2,3,9,6,7,5,4,1,10,8,11,0],dtype=int)
known=np.asarray(W["known_units"]).astype(int)
assert np.array_equal(np.sort(assignment),np.arange(12))
assert np.all(assignment[known>=0]==known[known>=0])

S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=100.0
np.savez("/work/answer.npz",S=S)

rows,cols=linear_sum_assignment(-S)
assert np.array_equal(cols,assignment)
# Every row has a unique maximum, and those maxima occupy distinct columns.
assert np.all((S==S.max(axis=1,keepdims=True)).sum(axis=1)==1)
unknown=np.where(known<0)[0]
remaining=sorted(set(range(12))-set(known[known>=0]))
totals=sorted(
    [sum(S[u,j] for u,j in zip(unknown,p)) for p in permutations(remaining)],
    reverse=True)
print("Unit-to-breed indices:",assignment.tolist())
print("Best total score:",float(S[rows,cols].sum()))
print("Gap to second-best anchor-preserving matching:",totals[0]-totals[1])
print("Saved /work/answer.npz:",S.shape,S.dtype,"finite:",bool(np.isfinite(S).all()))
