import numpy as np
z=np.load('/work/answer.npz')
for k in ['W_ih','W_hh','b_ih','b_hh','V','c']:
    a=z[k]; print(k,a.shape,a.dtype,np.all(np.isfinite(a)),np.abs(a).max())
print('W_hh columns',z['W_hh'].shape[1])
