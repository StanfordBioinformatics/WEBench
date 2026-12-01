# WHY: Inspect the residual subspace of the suspected foreign rows after projecting onto retained weight rows.
import numpy as np
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C-=C.mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for sig in [0,1,2,3]:
    R=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1) if sig else A
    Q=R[J]@np.linalg.pinv(R[G])
    E=R[J]-Q@R[G]
    print('smoothing',sig,'residual fractions',np.linalg.norm(E,axis=1)/np.linalg.norm(R[J],axis=1))
    print('residual cosines\n',E@E.T/np.outer(np.linalg.norm(E,axis=1),np.linalg.norm(E,axis=1)))
    print('residual singular values',np.linalg.svd(E,compute_uv=False))
    print('projection coefficients\n',Q)
V=(C@B).T
U,s,T=np.linalg.svd(np.c_[np.ones(12),V][G],full_matrices=True)
Z=T[9:].T
print('augmented outgoing nullspace dimension',Z.shape[1])
print('missing-row coordinates in nullspace\n',np.c_[np.ones(12),V][J]@Z)
