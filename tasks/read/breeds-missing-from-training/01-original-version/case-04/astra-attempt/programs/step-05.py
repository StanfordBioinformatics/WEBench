# WHY: Search a wider initialization-seed range using only weight correlations; verify candidates against independently sized weight tensors.
import numpy as np, time
a = np.asarray(W["conv1_w"]).reshape(32,45)
a = a / np.linalg.norm(a,axis=1,keepdims=True)
v = a.ravel()
print("First-row normalized fourth moment:", float(np.mean((a[0]*np.sqrt(45))**4)))
helper = '''
import numpy as np
def prefix_candidates(seeds, v):
    n = len(seeds)
    first = np.empty((181,n),dtype=np.uint32)
    x = np.asarray(seeds,dtype=np.uint32)
    first[0] = x
    total = np.zeros(n)
    def draw(k,x,first):
        y=(first[k]&np.uint32(0x80000000))|(first[k+1]&np.uint32(0x7fffffff))
        z=x^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        z^=z>>np.uint32(11)
        z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
        z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
        z^=z>>np.uint32(18)
        return (z&np.uint32(0xffffff)).astype(np.float64)/2**23-1
    for i in range(1,442):
        x=np.uint32(1812433253)*(x^(x>>np.uint32(30)))+np.uint32(i)
        if i<=180: first[i]=x
        if i>=397:
            k=i-397
            total+=v[k]*draw(k,x,first)
    keep=np.flatnonzero(total/np.sqrt(15)>.25)
    if len(keep)==0: return np.empty(0,dtype=np.uint32),np.empty(0)
    seeds=seeds[keep]
    x=x[keep]
    first=first[:,keep]
    total=total[keep]
    for i in range(442,577):
        x=np.uint32(1812433253)*(x^(x>>np.uint32(30)))+np.uint32(i)
        k=i-397
        total+=v[k]*draw(k,x,first)
    score=total/(4*np.sqrt(15))
    keep=np.flatnonzero(score>.4)
    return seeds[keep],score[keep]
'''
open("/work/weight_rng.py","w").write(helper)
exec(helper)
start=time.time()
full_matches=[]
prefix_hits=0
stopat=100000000
for lo in range(1000000,stopat,16384):
    seeds=np.arange(lo,min(lo+16384,stopat),dtype=np.uint32)
    hits,scores=prefix_candidates(seeds,v)
    prefix_hits+=len(hits)
    for seed, pre in zip(hits,scores):
        seed=int(seed)
        raw=np.random.RandomState(seed).randint(0,2**32,size=1440,dtype=np.uint32)
        u=(raw&np.uint32(0xffffff)).astype(np.float64)/2**23-1
        score=float(v@u/(32*np.sqrt(15)))
        if score>.2:
            full_matches.append((score,seed,float(pre)))
    if full_matches:
        break
print("Range reached:",lo,min(lo+16384,stopat))
print("Seconds:",time.time()-start,"prefix hits:",prefix_hits)
print("Full matches:",full_matches)
for score,seed,pre in full_matches:
    raw=np.random.RandomState(seed).randint(0,2**32,size=40000,dtype=np.uint32)
    u=(raw&np.uint32(0xffffff)).astype(np.float64)/2**23-1
    z=np.asarray(W["conv2_w"]).reshape(64,-1)
    z=z/np.linalg.norm(z,axis=1,keepdims=True)
    for off in [1440,1472]:
        b=u[off:off+z.size].reshape(z.shape)
        cos=np.sum(z*b,axis=1)/np.linalg.norm(b,axis=1)
        print("conv2 seed/offset/mean cosine:",seed,off,float(cos.mean()))
np.savez("/work/init_scan_wide.npz", matches=np.asarray(full_matches), reached=np.asarray([lo,min(lo+16384,stopat)]))
