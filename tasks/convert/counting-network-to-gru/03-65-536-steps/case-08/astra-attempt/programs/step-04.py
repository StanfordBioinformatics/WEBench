# WHY: Normalize units by inferred power-of-two scales, an exact weight transformation.
import numpy as np
s=np.array([1/16,4,1/8,8,8,2,1/4,1/8,1,1/8,1,1/4,2,8,1/16,2,1,1/8,8,1,16,4,1/2,1/4,1/8,16,2,1/8,8,1/8,1/8,1/8,4,1/4,16,1,1/16,2,8,1/16])
A=W['W']*s[None,:]/s[:,None]
B=W['U']/s[:,None]
d=W['b']/s
C=W['V']*s[None,:]
for i in range(40):
    print(f"{i:2}: b={d[i]:g}, U={B[i].tolist()}, recurrent={[(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])]}")
print("Normalized V:")
for j in range(4):
    print(j,[(int(i),float(C[j,i])) for i in np.flatnonzero(C[j])])
np.savez('/work/canonical.npz', W=A,U=B,b=d,V=C,c=W['c'],s=s)
