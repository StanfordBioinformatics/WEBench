# WHY: Encode the inferred permutation as an unambiguous score matrix and verify its consistency with the named anchors and schema.
import numpy as np
assignment=np.array([9,7,6,3,8,1,11,10,0,4,5,2],dtype=int)
assert np.array_equal(np.sort(assignment),np.arange(12))
known=W['known_units']
assert np.array_equal(assignment[known>=0],known[known>=0])
S=np.eye(12,dtype=np.float64)[assignment]
assert np.all(S.sum(axis=0)==1) and np.all(S.sum(axis=1)==1)
np.savez('/work/answer.npz',S=S)
print(assignment.tolist(), S.dtype, S.shape)
