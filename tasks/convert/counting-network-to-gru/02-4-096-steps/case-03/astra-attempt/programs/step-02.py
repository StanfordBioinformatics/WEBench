# WHY: Undo power-of-two coordinate scales and print equivalent symbolic recurrences.
import numpy as np
a=np.load('/work/source_weights.npz')
s=np.ones(50)
scales={
0:.25,1:4,2:.25,3:8,4:16,5:.5,6:.0625,7:16,8:2,9:.0625,
10:1,11:.0625,12:4,13:.0625,14:.0625,15:1,16:16,17:.25,
18:.125,19:2,20:4,21:8,22:1,23:16,24:2,25:.125,26:8,
27:2,28:2,29:4,30:.25,31:4,32:8,33:16,34:4,35:1,36:.5,
37:.5,38:4,39:1,40:.25,41:4,42:.0625,43:4,44:.0625,
45:4,46:4,47:.125,48:8,49:8
}
for i,v in scales.items(): s[i]=v
M=a['W']*s[None,:]/s[:,None]
B=a['U']/s[:,None]
d=a['b']/s
C=a['V']*s
np.savez('/work/normalized.npz', W=M,U=B,b=d,V=C,c=a['c'],scale=s)
for i in range(50):
    print(f'{i}: relu(',[(int(j),float(M[i,j])) for j in np.flatnonzero(M[i])],
          ' + x*',B[i].tolist(),'+',float(d[i]),')')
print('OUTPUTS')
for j in range(4):
    print(j, 'c=',a['c'][j], [(int(i),float(C[j,i])) for i in np.flatnonzero(C[j])])
