# WHY: Search shifted initialization streams against unchanged W2, allowing RNG draws before model construction.
import numpy as np, time, heapq
from scipy.signal import fftconvolve
a=np.load('/work/source_weights.npz')
B=a['W2'].ravel(); B=B-B.mean(); bn=np.linalg.norm(B)
seeds=list(range(1000))+[1001,1234,1337,1729,2024,2025,2026,2048,3141,31415,314159,271828,8675309,12345,123456,1234567,12345678,123456789,20240101,20250101,20260101,20240229,20250301,20250308,20250401,20250501,20250601,20250701,20250801,20250901,20251001,20251101,20251201]
t=time.time(); heap=[]; hit=[]
for seed in seeds:
    z=np.random.RandomState(seed).randint(0,2**32,size=135000,dtype=np.uint32)
    u=(z&0xffffff).astype(float)/2**24*2-1
    dot=fftconvolve(u,B[::-1],mode='valid')
    p=int(np.argmax(dot))
    score=dot[p]/(bn*np.linalg.norm(u[p:p+768]))
    item=(score,seed,p)
    if len(heap)<10: heapq.heappush(heap,item)
    elif score>heap[0][0]: heapq.heapreplace(heap,item)
    if score>.4:
        hit.append(item)
        print('strong match',item,flush=True)
        break
print('elapsed',time.time()-t,'best',sorted(heap,reverse=True))
np.save('/work/rng_shift_search.npy',np.array(sorted(heap,reverse=True)))
