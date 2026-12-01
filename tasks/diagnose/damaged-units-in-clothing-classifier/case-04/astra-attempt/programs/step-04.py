# WHY: Examine border-weight/bias invariants and test the known MT19937 float initialization mechanism.
import numpy as np
z=np.load("/work/source_weights.npz"); A=z["W1"]; b=z["b1"]
r=np.random.RandomState(0).randint(0,2**32,size=5,dtype=np.uint32)
print("MT19937 low-24-bit uniforms for seed 0:",(r&0xffffff)/2**24)
inds=np.array([0,1,2,3,24,25,26,27,28,29,54,55,756,757,782,783])
print("Border indices:",inds)
print("W1 border plus b1:\n",np.round(A[:,inds]+b[:,None],7))
print("Border first differences:\n",np.round(np.diff(A[:,:4],axis=1),7))
print("Raw W1 singular values:",np.linalg.svd(A,compute_uv=False))
np.save("/work/border_indices.npy",inds)
