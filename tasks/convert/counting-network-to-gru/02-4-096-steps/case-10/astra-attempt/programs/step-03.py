# WHY: Normalize the source's power-of-two rescaling and inspect the resulting circuit equations.
import numpy as np
s=np.ones(52)
vals={
0:4,1:1/16,2:2,3:1/2,4:2,5:1/2,6:1/16,7:1,8:1/2,9:8,
10:1,11:2,12:1/2,13:2,14:1/16,15:1,16:1/4,17:8,18:1,19:1/4,
20:1/4,21:1,22:2,23:1/8,24:1,25:1/8,26:1/2,27:8,28:2,29:1/4,
30:4,31:16,32:1/2,33:2,34:16,35:4,36:1/16,37:16,38:1,39:1/16,
40:1,41:1/16,42:16,43:8,44:2,45:1/4,46:1,47:8,48:1,49:1/2,50:4,51:2}
for i,v in vals.items(): s[i]=v
A=W["W"]*s[None,:]/s[:,None]; B=W["U"]/s[:,None]
d=W["b"]/s; O=W["V"]*s[None,:]
for i in range(52):
    print(f'{i:2}: b={d[i]:g} U={B[i]} W='+
          ' '.join(f'{j}:{A[i,j]:g}' for j in np.flatnonzero(A[i]))+
          ' V='+str(O[:,i]))
np.savez('/work/normalized.npz', W=A,U=B,b=d,V=O,c=W["c"],scales=s)
