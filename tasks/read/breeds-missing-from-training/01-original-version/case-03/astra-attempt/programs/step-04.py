# WHY: Search a broader seed range by reproducing only the initialization RNG, then verify candidates against all first-layer weights.
import numpy as np, time
code = r'''
import numpy as np
def scan(seeds, target, threshold=.60):
    seeds = np.asarray(seeds, dtype=np.uint32)
    n = len(seeds)
    low = np.empty((46,n),dtype=np.uint32)
    low[0] = seeds
    x = seeds.copy()
    t = np.asarray(target[:45],dtype=np.float32)
    t = t - t.mean()
    t /= np.linalg.norm(t)
    dot = np.zeros(n,dtype=np.float32)
    ss = np.zeros(n,dtype=np.float32)
    su = np.zeros(n,dtype=np.float32)
    for j in range(1,442):
        x = np.uint32(1812433253)*(x^(x>>np.uint32(30)))+np.uint32(j)
        if j <= 45:
            low[j] = x
        if j >= 397:
            i = j-397
            y = (low[i]&np.uint32(0x80000000)) | (low[i+1]&np.uint32(0x7fffffff))
            z = x ^ (y>>np.uint32(1)) ^ ((y&np.uint32(1))*np.uint32(0x9908b0df))
            z ^= z>>np.uint32(11)
            z ^= (z<<np.uint32(7))&np.uint32(0x9d2c5680)
            z ^= (z<<np.uint32(15))&np.uint32(0xefc60000)
            z ^= z>>np.uint32(18)
            u = (z&np.uint32(0xffffff)).astype(np.float32)/np.float32(8388608.)-1
            dot += u*t[i]
            ss += u*u
            su += u
    corr = dot / np.sqrt(ss-su*su/45)
    idx = np.flatnonzero(corr>threshold)
    return [(float(corr[k]), int(seeds[k])) for k in idx], (float(corr.max()),int(seeds[corr.argmax()]))
'''
open("/work/seedscan.py","w").write(code)
exec(code)
a = W["conv1_w"].reshape(32,45)
target = (a/np.linalg.norm(a,axis=1,keepdims=True)).ravel()
# Verify the RNG reconstruction against NumPy's MT19937 outputs.
small=np.arange(10,dtype=np.uint32)
matches, top=scan(small,target,threshold=-2)
errors=[]
for c,s in matches:
    raw=np.random.RandomState(s).randint(0,2**32,size=45,dtype=np.uint32)
    u=(raw&0xffffff).astype(float)/8388608.-1
    errors.append(abs(c-np.corrcoef(u,a[0])[0,1]))
print("RNG comparison maximum error:",max(errors))
start=time.time()
hits=[]
tops=[]
for lo,hi in [(100000,2000000),(20200000,20280000)]:
    for first in range(lo,hi,100000):
        h,t=scan(np.arange(first,min(first+100000,hi),dtype=np.uint32),target)
        hits+=h
        tops.append(t)
verified=[]
for c,s in hits:
    raw=np.random.RandomState(s).randint(0,2**32,size=1440,dtype=np.uint32)
    u=(raw&0xffffff).astype(float)/8388608.-1
    verified.append((float(u@target/(np.linalg.norm(u)*np.sqrt(32))),s,c))
verified.sort(reverse=True)
print("elapsed:",time.time()-start,"partial hits:",len(hits))
print("best full-layer matches:",verified[:20])
print("best partial match:",max(tops))
np.savez("/work/broad_seed_search.npz",verified=np.array(verified),tops=np.array(tops))
