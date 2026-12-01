# WHY: Compare high-frequency W1 weight components and W2 weights against candidate initialization streams, using weights only.
import numpy as np, time
from scipy.ndimage import gaussian_filter1d
z=np.load('/work/source.npz'); A=z['W1']; B=z['W2']
Ah=A.reshape(12,2,48); Ah=(Ah-gaussian_filter1d(Ah,1.5,axis=-1)).reshape(12,96)
Ah/=np.linalg.norm(Ah,axis=1,keepdims=True)
BF=(B-B.mean(axis=0)).ravel(); BF/=np.linalg.norm(BF)
topA=[]; topB=[]; t=time.time()
for seed in range(1000000):
    r=np.random.RandomState(seed).randint(0,2**32,size=4236,dtype=np.uint32)
    f=(r&0xffffff).astype(float)/2**24-.5
    fc=f[:1152].reshape(12,96)
    ac=(fc*Ah).sum(axis=1)/np.linalg.norm(fc,axis=1)
    score=np.sort(ac)[3:].mean()
    bc=f[1164:4236]@BF/np.linalg.norm(f[1164:4236])
    if len(topA)<6 or score>topA[-1][0]:
        topA.append((score,seed,ac.copy()));topA.sort(key=lambda v:-v[0]);topA=topA[:6]
    if len(topB)<6 or bc>topB[-1][0]:
        topB.append((bc,seed));topB.sort(reverse=True);topB=topB[:6]
    if score>.45 or bc>.4:
        print('STRONG MATCH',seed,score,bc); break
print('time',time.time()-t)
print('W1 best:')
for v in topA: print(v)
print('W2 best:',topB)
np.savez('/work/seed_search2.npz',seedsA=np.array([v[1] for v in topA]),scoresA=np.array([v[0] for v in topA]),seedsB=np.array([v[1] for v in topB]),scoresB=np.array([v[0] for v in topB]))
