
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
