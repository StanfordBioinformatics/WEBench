# WHY: Apply an exact diagonal change of coordinates to the source weights.
import numpy as np
w=np.load('/work/source_weights.npz')
s=np.zeros(48)
values={
0:1,1:16,2:.5,3:.125,4:.125,5:4,6:.5,7:.125,8:16,9:.5,
10:.0625,11:.125,12:.125,13:16,14:8,15:8,16:2,17:.5,18:4,19:1,
20:.5,21:8,22:4,23:.25,24:.125,25:16,26:.0625,27:.125,28:.0625,
29:.0625,30:4,31:.125,32:2,33:.125,34:.125,35:.5,36:4,37:.125,
38:.0625,39:.0625,40:16,41:2,42:.0625,43:4,44:8,45:.5,46:.125,47:2}
for i,v in values.items():s[i]=v
A=w['W']*s[None,:]/s[:,None]
U=w['U']/s[:,None];b=w['b']/s;V=w['V']*s[None,:]
np.savez('/work/normalized.npz',W=A,U=U,b=b,V=V,c=w['c'],scale=s)
for i in range(48):
    terms=[f'{A[i,j]:g}*h{j}' for j in np.flatnonzero(A[i])]
    terms += [f'{U[i,j]:g}*x{j}' for j in np.flatnonzero(U[i])]
    if b[i]:terms +=[f'{b[i]:g}']
    print(f'h{i} = relu('+' + '.join(terms)+')', 'V:',V[:,i])
