# WHY: Undo hidden-unit rescaling algebraically and print normalized weight equations.
import numpy as np
a=np.load('/work/source_weights.npz')
s=np.ones(48)
auto=[5,16,33,36,17,19,37,23,24,32,42,29]
for i in auto:
    s[i]=2*abs(a['U'][i,0])
known={0:1,46:.125,39:.0625,45:.5,34:.125,7:.125,
22:4,31:.125,26:.0625,21:8,18:4,10:.0625,11:.125,27:.125,
20:.5,8:16,14:8,2:.5,28:.0625,25:16,4:.125,40:16,
9:.5,12:.125,38:.0625,41:2,
30:4,13:16,6:.5,35:.5,15:8,47:2,43:4,3:.125,
1:16,44:8}
for i,v in known.items(): s[i]=v
assert len(set(auto)|set(known))==48
An=a['W']*s[None,:]/s[:,None]
Un=a['U']/s[:,None]
bn=a['b']/s
Cn=a['V']*s[None,:]
np.savez('/work/normalized.npz',W=An,U=Un,b=bn,V=Cn,c=a['c'],s=s)
for i in range(48):
    print(i,'b',bn[i], 'U',Un[i].tolist(),
          'W',[(j,float(v)) for j,v in enumerate(An[i]) if v],
          'V',Cn[:,i].tolist())
