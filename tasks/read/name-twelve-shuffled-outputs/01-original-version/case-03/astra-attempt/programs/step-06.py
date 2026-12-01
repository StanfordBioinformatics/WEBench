# WHY: Search a wider range of initialization seeds using weight correlation.
# The vectorized PRNG is checked against NumPy before use.
import numpy as np, time
def first_mt(seeds, n=90):
    seeds=np.asarray(seeds,dtype=np.uint32)
    early=np.empty((n+1,len(seeds)),dtype=np.uint32)
    late=np.empty((n,len(seeds)),dtype=np.uint32)
    cur=seeds.copy()
    early[0]=cur
    with np.errstate(over='ignore'):
        for i in range(1,397+n):
            cur=np.uint32(1812433253)*(cur^(cur>>np.uint32(30)))+np.uint32(i)
            if i<=n: early[i]=cur
            if i>=397: late[i-397]=cur
    v=(early[:-1]&np.uint32(0x80000000))|(early[1:]&np.uint32(0x7fffffff))
    y=late^(v>>np.uint32(1))^((v&np.uint32(1))*np.uint32(0x9908b0df))
    y^=y>>np.uint32(11)
    y^=(y<<np.uint32(7))&np.uint32(0x9d2c5680)
    y^=(y<<np.uint32(15))&np.uint32(0xefc60000)
    y^=y>>np.uint32(18)
    return y
for seed in [0,1,977,20250101]:
    assert np.array_equal(first_mt([seed])[:,0],
                          np.random.RandomState(seed).randint(0,2**32,90,dtype=np.uint32))
a=W["conv1_w"].reshape(32,45).copy()
a/=np.linalg.norm(a,axis=1,keepdims=True)
flat=a.ravel()
t=a[0]-a[0].mean()
t/=np.linalg.norm(t)
hits=[]
tops=[]
t0=time.time()
for start in range(0,1000000,8192):
    seeds=np.arange(start,min(start+8192,1000000),dtype=np.uint32)
    r=first_mt(seeds)
    variants=[
        ((r[:45]&0xffffff).astype(float)/2**24-.5,"torch"),
        (r[:45].astype(float)/2**32-.5,"high"),
        (r[::2].astype(float)/2**32-.5,"double")]
    for z,kind in variants:
        z-=z.mean(axis=0)
        s=(t@z)/np.linalg.norm(z,axis=0)
        ii=int(np.argmax(s))
        tops.append((float(s[ii]),int(seeds[ii]),kind))
        for i in np.flatnonzero(s>.72):
            seed=int(seeds[i])
            rr=np.random.RandomState(seed).randint(0,2**32,2880,dtype=np.uint32)
            if kind=="torch": zz=(rr[:1440]&0xffffff).astype(float)/2**24-.5
            elif kind=="high": zz=rr[:1440].astype(float)/2**32-.5
            else: zz=rr[::2].astype(float)/2**32-.5
            full=float(np.dot(flat,zz)/(np.linalg.norm(flat)*np.linalg.norm(zz)))
            hits.append((full,seed,kind,float(s[i])))
print("First-filter top:",sorted(tops,reverse=True)[:15])
print("Full-tensor validation:",sorted(hits,reverse=True)[:20])
print("Seconds:",time.time()-t0)
np.savez("/work/wide_seed_hits.npz",hits=np.array(hits,dtype=str))
open("/work/prng.py","w").write(
    "import numpy as np\n"+__import__("inspect").getsource(first_mt))
