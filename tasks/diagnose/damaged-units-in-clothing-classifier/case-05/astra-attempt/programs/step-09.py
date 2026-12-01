# WHY: Complete a bounded weight-only search for a shifted initialization fingerprint.
import numpy as np, time, heapq
from scipy.signal import fftconvolve
a=np.load('/work/source_weights.npz')
B=a['W2'].ravel(); B=B-B.mean(); bn=np.linalg.norm(B)
t=time.time(); heap=[]; hit=[]
for seed in range(1000,20000):
    z=np.random.RandomState(seed).randint(0,2**32,size=135000,dtype=np.uint32)
    u=(z&0xffffff).astype(float)/2**24*2-1
    dot=fftconvolve(u,B[::-1],mode='valid')
    p=int(np.argmax(dot)); score=dot[p]/(bn*np.linalg.norm(u[p:p+768]))
    item=(score,seed,p)
    if len(heap)<10: heapq.heappush(heap,item)
    elif score>heap[0][0]: heapq.heapreplace(heap,item)
    if score>.4:
        hit.append(item); print('strong match',item,flush=True); break
print('elapsed',time.time()-t,'best',sorted(heap,reverse=True))
np.save('/work/rng_shift_extended.npy',np.array(sorted(heap,reverse=True)))
