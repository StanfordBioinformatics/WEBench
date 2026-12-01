# WHY: Undo the source's power-of-two rescaling algebraically and inspect the resulting recurrences.
import numpy as np
a = np.load('/work/source.npz')
s = np.array([
    1/16,4,1/8,8,8,2,1/4,1/8,1,1/8,
    1,1/4,2,8,1/16,2,1,1/8,8,1,
    16,4,1/2,1/4,1/8,16,2,1/8,8,1/8,
    1/8,1/8,4,1/4,16,1,1/16,2,8,1/16
], dtype=np.float64)
names = {
0:'d2+',1:'hold24_store+',2:'hold24_load+',3:'d4+',4:'d3+',
5:'C_-+',6:'count24',7:'A_-+',8:'A_--',9:'B_+-',
10:'once_store+',11:'hold250_load+',12:'d2-',13:'d4-',14:'B_-+',
15:'read-',16:'d1-',17:'count250',18:'constant',19:'once_load-',
20:'d3-',21:'B_--',22:'hold24_store-',23:'hold250_store-',
24:'hold250_load-',25:'C_--',26:'hold24_load-',27:'pulse250',
28:'pulse24',29:'A_+-',30:'B_++',31:'C_++',32:'C_+-',
33:'hold250_store+',34:'once_store-',35:'d1+',36:'once_load+',
37:'A_++',38:'read+',39:'first_step'}
G = a['W']*s[None,:]/s[:,None]
D = a['U']/s[:,None]
b = a['b']/s
O = a['V']*s[None,:]
for i in range(40):
    terms = [(names[j],float(G[i,j])) for j in np.flatnonzero(G[i])]
    print(names[i], 'b=',b[i], 'U=',D[i].tolist(), 'W=',terms, 'V=',O[:,i].tolist())
np.savez('/work/canonical.npz', W=G,U=D,b=b,V=O,c=a['c'],scales=s)
