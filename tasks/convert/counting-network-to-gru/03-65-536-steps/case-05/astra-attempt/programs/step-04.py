# WHY: Undo the source's power-of-two rescaling and verify its symbolic equations.
import numpy as np
a=np.load("/work/source_weights.npz")
W,U,b,V,c=(a[k] for k in ("W","U","b","V","c"))
scales={
0:.25,1:2,2:1,3:16,4:8,5:.25,6:.25,7:4,8:8,9:2,
10:1,11:16,12:.5,13:2,14:.125,15:4,16:1,17:.0625,18:16,
19:.5,20:1,21:.25,22:1,23:.125,24:1,25:.125,26:8,27:4,
28:2,29:16,30:.125,31:16,32:8,33:2,34:.125,35:.125,36:2,
37:4,38:.5,39:16,40:8,41:.125,42:.5,43:8,44:.0625,45:2,
46:1,47:8,48:.125,49:1,50:.5,51:1}
s=np.array([scales[i] for i in range(52)])
A=W*s[None,:]/s[:,None]; B=U/s[:,None]; d=b/s
O=V*s[None,:]
for i in range(52):
    terms=" ".join(f"{A[i,j]:g}*q{j}" for j in np.flatnonzero(A[i]))
    print(f"{i:2}: b={d[i]:g} U={B[i]} | {terms} | V={O[:,i]}")
np.savez("/work/normalized_source.npz", W=A,U=B,b=d,V=O,c=c,scales=s)
