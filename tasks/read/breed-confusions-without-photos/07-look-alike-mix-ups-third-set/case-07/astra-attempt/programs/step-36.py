# WHY: Write the selected predeclared score matrix and verify that supplied weights remain unchanged.
import numpy as np
bank=np.load('/work/candidate_maps.npy')
f=bank[237]
assert np.array_equal(f,np.array([4,3,7,0,1,2,5,6]))
S=np.eye(8,dtype=np.float64)[f]
np.savez('/work/answer.npz',S=S)
original=np.load('/work/weight_copy.npz')
assert all(np.array_equal(original[n],W[n]) for n in original.files)
print('Saved /work/answer.npz')
print('S:',S.shape,S.dtype,'row argmaxes:',S.argmax(axis=1).tolist())
print('All supplied weight arrays unchanged.')
