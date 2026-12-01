# WHY: Optimize and verify the PRNG computation before a broader weight-alignment
# search. The benchmark compares generated integers, not network behavior.
import numpy as np, time, sys
sys.path.insert(0,"/work")
from prng import first_mt
code=r'''
import numpy as np, time
def first_mt_fast(seeds,n=45):
    seeds=np.asarray(seeds,dtype=np.uint32)
    early=np.empty((n+1,len(seeds)),dtype=np.uint32)
    late=np.empty((n,len(seeds)),dtype=np.uint32)
    cur=seeds.copy(); tmp=np.empty_like(cur)
    early[0]=cur
    for i in range(1,397+n):
        np.right_shift(cur,30,out=tmp)
        np.bitwise_xor(cur,tmp,out=cur)
        np.multiply(cur,np.uint32(1812433253),out=cur)
        np.add(cur,np.uint32(i),out=cur)
        if i<=n: early[i]=cur
        if i>=397: late[i-397]=cur
    v=(early[:-1]&np.uint32(0x80000000))|(early[1:]&np.uint32(0x7fffffff))
    y=late^(v>>np.uint32(1))^((v&np.uint32(1))*np.uint32(0x9908b0df))
    y^=y>>np.uint32(11)
    y^=(y<<np.uint32(7))&np.uint32(0x9d2c5680)
    y^=(y<<np.uint32(15))&np.uint32(0xefc60000)
    y^=y>>np.uint32(18)
    return y
def scan_range(args):
    start0,end,template_path,batch=args
    a=np.load(template_path); t=a[:45].astype(np.float32)
    t-=t.mean();t/=np.linalg.norm(t)
    best=(-1,0);hits=[];t0=time.time()
    for start in range(start0,end,batch):
        seeds=np.arange(start,min(start+batch,end),dtype=np.uint32)
        r=first_mt_fast(seeds)
        z=(r&0xffffff).astype(np.float32)*(1/2**24)-.5
        norm=np.sqrt(np.sum(z*z,axis=0)-np.sum(z,axis=0)**2/45)
        s=np.sum(t[:,None]*z,axis=0)/norm
        ii=int(np.argmax(s))
        if s[ii]>best[0]:best=(float(s[ii]),int(seeds[ii]))
        for i in np.flatnonzero(s>.72):
            seed=int(seeds[i])
            rr=np.random.RandomState(seed).randint(0,2**32,1440,dtype=np.uint32)
            zz=(rr&0xffffff).astype(float)/2**24-.5
            full=float(np.dot(a,zz)/(np.linalg.norm(a)*np.linalg.norm(zz)))
            hits.append((full,seed,float(s[i])))
            if full>.5:
                return dict(best=best,hits=hits,end=int(seeds[-1]),seconds=time.time()-t0)
    return dict(best=best,hits=hits,end=int(seeds[-1]),seconds=time.time()-t0)
'''
open("/work/seed_search.py","w").write(code)
from seed_search import first_mt_fast,scan_range
test=np.arange(100,dtype=np.uint32)
assert np.array_equal(first_mt(test,45),first_mt_fast(test))
a=W["conv1_w"].reshape(32,45).copy()
a/=np.linalg.norm(a,axis=1,keepdims=True)
np.save("/work/conv1_template.npy",a.ravel())
for batch in [2048,8192,16384,32768]:
    result=scan_range((30000000,31000000,"/work/conv1_template.npy",batch))
    print("Batch",batch,result)
try:
    import multiprocessing as mp
    t0=time.time()
    with mp.get_context("fork").Pool(2) as pool:
        rr=pool.map(scan_range,[(31000000,33000000,"/work/conv1_template.npy",8192),
                                (33000000,35000000,"/work/conv1_template.npy",8192)])
    print("Parallel benchmark:",rr,"wall",time.time()-t0)
except Exception as e:
    print("Parallel benchmark unavailable:",repr(e))
