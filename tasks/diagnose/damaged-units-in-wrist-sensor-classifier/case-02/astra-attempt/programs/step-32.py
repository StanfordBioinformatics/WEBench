# WHY: Look for initialization fingerprints in the overwritten weight rows, using a bounded neighborhood of the verified source seed.
import numpy as np,time
from scipy.ndimage import gaussian_filter1d
z=np.load('/work/source.npz');seed=int(np.load('/work/full_seed_scan.npz')['hits'][0])
bad=np.array([4,6,7]);A=z['W1'][bad].reshape(3,2,48)
H=A-gaussian_filter1d(A,1.5,axis=-1);H=H.reshape(3,96);H/=np.linalg.norm(H,axis=1,keepdims=True)
seeds=set(range(seed-20000,seed+20001))
for d in [100000,1000000,999999,10000000,100000000,1000,10000,12345,98765]:
    for sign in [-1,1]:
        for e in range(-10,11):seeds.add((seed+sign*d+e)&0xffffffff)
top=[]; t=time.time()
for s in sorted(seeds):
    r=np.random.RandomState(s).randint(0,2**32,size=1152,dtype=np.uint32)
    init=((r&0xffffff).astype(float)/2**24-.5).reshape(12,2,48)
    hp=(init-gaussian_filter1d(init,1.5,axis=-1)).reshape(12,96)
    hp/=np.linalg.norm(hp,axis=1,keepdims=True)
    cc=H@hp.T;loc=np.argmax(cc,axis=1);vals=cc[np.arange(3),loc]
    score=vals.mean()
    if len(set(loc))<3:score-=.08
    if len(top)<10 or score>top[-1][0]:
        top.append((score,s,loc.copy(),vals.copy()));top.sort(key=lambda x:-x[0]);top=top[:10]
print('time',time.time()-t,'best donor fingerprints:')
for r in top:print(r)
np.savez('/work/donor_fingerprint.npz',top=np.array(top,dtype=object))
