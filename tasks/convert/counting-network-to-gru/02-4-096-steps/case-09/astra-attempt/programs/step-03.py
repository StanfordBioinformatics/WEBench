# WHY: Undo the power-of-two rescaling algebraically and inspect the canonical equations.
import numpy as np
d=np.load('/work/source_weights.npz')
s=np.zeros(48)
scales={
0:1,1:16,2:.5,3:.125,4:.125,5:4,6:.5,7:.125,
8:16,9:.5,10:.0625,11:.125,12:.125,13:16,14:8,15:8,
16:2,17:.5,18:4,19:1,20:.5,21:8,22:4,23:.25,
24:.125,25:16,26:.0625,27:.125,28:.0625,29:.0625,
30:4,31:.125,32:2,33:.125,34:.125,35:.5,36:4,
37:.125,38:.0625,39:.0625,40:16,41:2,42:.0625,
43:4,44:8,45:.5,46:.125,47:2}
for i,v in scales.items(): s[i]=v
A=d['W']*s[None,:]/s[:,None]
B=d['U']/s[:,None]
b=d['b']/s
C=d['V']*s[None,:]
np.savez('/work/canonical.npz',W=A,U=B,b=b,V=C,c=d['c'],scales=s)
for i in range(48):
    print(i,'previous',[(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          'input',B[i].tolist(),'bias',b[i])
for j in range(4):
    print('output',j,'constant',d['c'][j],
          'terms',[(int(i),float(C[j,i])) for i in np.flatnonzero(C[j])])
print('Maximum first-counter pulses by horizon:',4096//49)
print('Second counter threshold:',136)
