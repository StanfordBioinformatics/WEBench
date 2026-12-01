# WHY: Search MT19937 initialization seeds with array arithmetic and validate any matches on other filters.
import numpy as np, time
from pathlib import Path
helper = r'''
import numpy as np
def scan(lo,hi,target,batch=8192,threshold=.75):
    target=np.asarray(target,dtype=np.float64).reshape(3,15).copy()
    target-=target.mean(axis=1,keepdims=True)
    target/=np.linalg.norm(target)
    hits=[]
    for base in range(lo,hi,batch):
        n=min(batch,hi-base)
        prev=np.arange(base,base+n,dtype=np.uint64).astype(np.uint32)
        tmp=np.empty(n,dtype=np.uint32)
        first=np.empty((174,n),dtype=np.uint32);first[0]=prev
        dot=np.zeros((2,n));sq=np.zeros((2,n));sm=np.zeros((2,n))
        for i in range(1,570):
            np.right_shift(prev,30,out=tmp)
            np.bitwise_xor(prev,tmp,out=prev)
            np.multiply(prev,np.uint32(1812433253),out=prev)
            np.add(prev,np.uint32(i),out=prev)
            if i<174: first[i]=prev
            if 397<=i<442 or 525<=i<570:
                oi=0 if i<442 else 1
                k=i-397
                j=k-oi*128
                y=(first[k]&np.uint32(0x80000000))|(first[k+1]&np.uint32(0x7fffffff))
                y=prev^(y>>1)^((np.uint32(0)-(y&np.uint32(1)))&np.uint32(0x9908b0df))
                y^=y>>11;y^=(y<<7)&np.uint32(0x9d2c5680)
                y^=(y<<15)&np.uint32(0xefc60000);y^=y>>18
                u=(y&np.uint32(0xffffff)).astype(np.float64)/2**24-.5
                dot[oi]+=target.ravel()[j]*u
                sq[oi]+=u*u;sm[oi]+=u
                if j%15==14:
                    sq[oi]-=sm[oi]**2/15
                    sm[oi].fill(0)
        corr=dot/np.sqrt(sq)
        for oi,j in zip(*np.where(corr>threshold)):
            hits.append((base+int(j),128*int(oi),float(corr[oi,j])))
    return hits
'''
Path("/work/seed_scan_numpy.py").write_text(helper)
exec(helper)
start=time.time()
hits=scan(0,10_000_000,np.asarray(W["conv1_w"])[0])
print("Seconds:",round(time.time()-start,2))
print("First-filter matches:",hits)
np.save("/work/seed_hits_0_10m.npy",np.asarray(hits).reshape(-1,3))
full=np.asarray(W["conv1_w"]).copy()
full-=full.mean(axis=(2,3),keepdims=True)
for seed,off,_ in hits:
    raw=np.random.RandomState(seed).randint(0,2**32,off+1440,dtype=np.uint32)
    u=((raw[off:]&0xffffff).astype(float)/2**24-.5).reshape(32,3,3,5)
    u-=u.mean(axis=(2,3),keepdims=True)
    cor=(u*full).sum(axis=(1,2,3))/(
        np.linalg.norm(u.reshape(32,-1),axis=1)*np.linalg.norm(full.reshape(32,-1),axis=1))
    print("Full validation",seed,off,"mean",round(float(cor.mean()),4),
          "first eight",np.round(cor[:8],3))
