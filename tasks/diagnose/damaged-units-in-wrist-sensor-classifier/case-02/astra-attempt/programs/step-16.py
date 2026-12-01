# WHY: Search for an exact retained PRNG subsequence in the weights, allowing unknown initialization offsets.
import numpy as np, time
z=np.load('/work/source.npz')
bound=float(np.float32(1/np.sqrt(12)))
target=np.rint((z['W2'][169]+bound)/(2*bound)*2**24).astype(np.uint32)
t=time.time(); hits=[]; tested=0
for seed in range(10000):
    r=np.random.RandomState(seed).randint(0,2**32,size=220000,dtype=np.uint32)
    r &= 0xffffff
    ps=np.flatnonzero(r[:-11]==target[0])
    for p in ps:
        if np.array_equal(r[p:p+12],target):
            hits.append((seed,int(p),int(p)-3192))
            print('EXACT MATCH',hits[-1])
    tested+=1
    if hits: break
print('tested',tested,'seconds',time.time()-t,'hits',hits)
np.savez('/work/exact_seed_search.npz',hits=np.array(hits),target=target)
