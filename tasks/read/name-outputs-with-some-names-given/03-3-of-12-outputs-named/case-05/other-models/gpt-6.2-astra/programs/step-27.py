# WHY: Write the inferred matching as the score matrix, verifying that it is bijective and agrees with every public anchor.
import numpy as np
j=np.array([3,10,2,8,5,7,0,6,11,1,4,9])
assert np.array_equal(np.sort(j),np.arange(12))
known=np.asarray(W['known_units'])
assert np.all((known==-1)|(known==j))
S=np.eye(12,dtype=np.float64)[j]
np.savez('/work/answer.npz',S=S)
print(S.shape,S.dtype,S.argmax(axis=1))
