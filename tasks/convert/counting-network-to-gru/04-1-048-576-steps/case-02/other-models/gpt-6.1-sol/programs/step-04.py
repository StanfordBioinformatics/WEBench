# WHY: Normalize source coefficients algebraically to verify the proposed mechanism, without evaluating any input sequence.
import numpy as np
s=np.array([2,4,.125,.5,2,.0625,1,.25,16,1,8,8,2,.5,.5,.25,4,.125,16,.25,.0625,2,4,.125,.125,8,16,16,4,.0625,.25,2,2,.0625,.0625,.5,.0625,2,8,16,.0625,.25,8,4,2,.125,.25,4,.0625,2,16,16])
A=W["W"]*s[None,:]/s[:,None]
B=W["U"]/s[:,None]; d=W["b"]/s
C=W["V"]*s[None,:]
np.savez("/work/normalized.npz", W=A,U=B,b=d,V=C,c=W["c"],scales=s)
for i in range(52):
    print(i,"b",d[i],"U",B[i].tolist(),"W",[(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],"V",C[:,i].tolist())
