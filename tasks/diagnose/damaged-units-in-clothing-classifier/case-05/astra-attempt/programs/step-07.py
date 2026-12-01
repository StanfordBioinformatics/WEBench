# WHY: Extend the source-initialization fingerprint search over seeds, using only W2 and W3.
import numpy as np, time, heapq
a=np.load('/work/source_weights.npz')
B=a['W2'].ravel(); B=B-B.mean(); bn=np.linalg.norm(B)
C=a['W3'].ravel(); cn=np.linalg.norm(C)
heap=[]; t=time.time(); found=[]
for seed in range(50000,1000000):
    z=np.random.RandomState(seed).randint(0,2**32,size=10902,dtype=np.uint32)
    v=(z[9420:10188]&0xffffff).astype(float)/2**24*2-1
    corr=(v@B)/(np.linalg.norm(v)*bn)
    if len(heap)<10 or corr>heap[0][0]:
        c=(z[10252:10892]&0xffffff).astype(float)/2**24*2-1
        cc=(c@C)/(np.linalg.norm(c)*cn)
        item=(corr,cc,seed)
        if len(heap)<10: heapq.heappush(heap,item)
        else: heapq.heapreplace(heap,item)
        if corr>.35 and cc>.15:
            found.append(item)
            print('Strong match',item,flush=True)
            break
print('elapsed',time.time()-t,'last seed',seed,'best',sorted(heap,reverse=True))
np.save('/work/rng_search_extended.npy',np.array(sorted(heap,reverse=True)))
