# WHY: Conjugate the source weights by inferred positive unit scales and inspect the resulting symbolic recurrences.
import numpy as np
s=np.array([.5,.0625,4,8,.5,1,2,.25,4,1,8,1,.0625,.5,1,.25,4,.5,8,16,1,.5,.25,16,16,8,8,1,2,8,16,4,8,.125,4,.125,4,.125,2,8,4,8])
A=W['W']*s[None,:]/s[:,None]
B=W['U']/s[:,None]
d=W['b']/s
C=W['V']*s[None,:]
for i in range(42):
    print(i, 'prev', {int(j):A[i,j].item() for j in np.flatnonzero(A[i])}, 'in',B[i], 'bias',d[i],'out',C[:,i])
np.save('/work/scales.npy',s)
