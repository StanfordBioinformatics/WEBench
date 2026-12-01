# WHY: Undo the source's power-of-two rescaling and expose its exact component equations.
import numpy as np
d=np.load('/work/source_weights.npz')
s=np.array([.5,.0625,4,8,.5,1,2,.25,4,1,8,1,.0625,.5,1,.25,4,.5,8,16,1,.5,.25,16,16,8,8,1,2,8,16,4,8,.125,4,.125,4,.125,2,8,4,8])
A=d['W']*s[None,:]/s[:,None]
B=d['U']/s[:,None]
bb=d['b']/s
C=d['V']*s[None,:]
np.savez('/work/canonical_source.npz', W=A,U=B,b=bb,V=C,c=d['c'],scale=s)
for i in range(42):
    print(i, 'b',bb[i], 'U',B[i].tolist(),
          'W',[(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          'V',C[:,i].tolist())
