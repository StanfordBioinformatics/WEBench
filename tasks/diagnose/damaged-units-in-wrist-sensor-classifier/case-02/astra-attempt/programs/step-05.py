# WHY: Search initialization seeds by parameter correlation, a weight-only comparison.
import numpy as np, time
from scipy.ndimage import gaussian_filter1d
z=np.load('/work/source.npz'); A=z['W1']; B=z['W2']
Ah=A.reshape(12,2,48)
Ah=(Ah-gaussian_filter1d(Ah,2,axis=-1)).reshape(12,96)
BF=B.ravel(); BF=BF-BF.mean()
t=time.time(); top=[]
for seed in range(100000):
    u=np.random.RandomState(seed).randint(0,2**32,size=4492,dtype=np.uint32)
    f=(u&0xffffff).astype(np.float64)/2**24-.5
    corr=float(f[1164:4236]@BF / (np.linalg.norm(f[1164:4236])*np.linalg.norm(BF)))
    if len(top)<15 or corr>top[-1][0]:
        ac=(f[:1152].reshape(12,96)*Ah).sum(axis=1)/np.sqrt((f[:1152].reshape(12,96)**2).sum(axis=1)*(Ah**2).sum(axis=1))
        top.append((corr,seed,ac)); top.sort(key=lambda q:-q[0]);top=top[:15]
    if corr>.4:
        print('Strong match',seed,corr); break
print('seconds',time.time()-t)
for v in top: print(v)
np.savez('/work/seed_search.npz',seeds=np.array([v[1] for v in top]),corr=np.array([v[0] for v in top]))
