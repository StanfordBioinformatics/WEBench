# WHY: Search initialization seeds using corner-weight fingerprints and validate matches across W1 rows only.
import numpy as np, time, multiprocessing as mp
from pathlib import Path
code = r'''
import numpy as np
from pathlib import Path
D=np.load("/work/source.npz")
A=D["W1"]
target=(A[0,[1,26,27]]-A[0,0])*(2**24*14)
tol=6000.
def output(a,b,c):
    y=(a&np.uint32(0x80000000))|(b&np.uint32(0x7fffffff))
    z=c^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
    z^=z>>np.uint32(11)
    z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
    z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
    z^=z>>np.uint32(18)
    return (z&np.uint32(0xffffff)).astype(np.int32)
def validate(seed):
    raw=np.random.RandomState(seed).randint(0,2**32,size=10902,dtype=np.uint32)
    u=(raw&np.uint32(0xffffff)).astype(np.float32)/np.float32(2**24)
    init=(u[:9408]*np.float32(2/28)-np.float32(1/28)).reshape(12,784)
    ix=[0,1,26,27]
    residual=np.std(A[:,ix]-init[:,ix],axis=1)
    if (residual<.001).sum()>=9:
        b1=u[9408:9420]*np.float32(2/28)-np.float32(1/28)
        W2=(u[9420:10188]*np.float32(2/np.sqrt(12))-np.float32(1/np.sqrt(12))).reshape(64,12)
        b2=u[10188:10252]*np.float32(2/np.sqrt(12))-np.float32(1/np.sqrt(12))
        W3=(u[10252:10892]*np.float32(.25)-np.float32(.125)).reshape(10,64)
        b3=u[10892:10902]*np.float32(.25)-np.float32(.125)
        np.savez("/work/recovered_initialization.npz",W1=init.astype(float),b1=b1.astype(float),
                 W2=W2.astype(float),b2=b2.astype(float),W3=W3.astype(float),b3=b3.astype(float),
                 seed=np.array(seed),residual=residual)
    return residual
def scan(bounds):
    start,end=bounds
    hits=[]
    for begin in range(start,end,20000):
        if Path("/work/recovered_initialization.npz").exists(): break
        seeds=np.arange(begin,min(begin+20000,end),dtype=np.uint32)
        p=seeds.copy(); save={0:seeds}
        for i in range(1,399):
            p=np.uint32(1812433253)*(p^(p>>np.uint32(30)))+np.uint32(i)
            if i in (1,2,26,27,28,397): save[i]=p.copy()
        q0=output(save[0],save[1],save[397]); q1=output(save[1],save[2],p)
        keep=np.flatnonzero(np.abs(q1-q0-target[0])<tol)
        if not len(keep): continue
        pp=p[keep]; q=q0[keep]; seedsel=seeds[keep]
        for i in range(399,425):
            pp=np.uint32(1812433253)*(pp^(pp>>np.uint32(30)))+np.uint32(i)
            if i==423: p423=pp.copy()
        q26=output(save[26][keep],save[27][keep],p423)
        q27=output(save[27][keep],save[28][keep],pp)
        err=np.maximum(abs(q26-q-target[1]),abs(q27-q-target[2]))
        for j in np.flatnonzero(err<tol):
            seed=int(seedsel[j]); res=validate(seed)
            hits.append((seed,float(err[j]),res.tolist()))
    return start,end,hits
'''
Path("/work/seed_full.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from seed_full import scan
t=time.time()
ranges=[(i,min(i+25000000,500000000)) for i in range(0,500000000,25000000)]
hits=[]
with mp.get_context("fork").Pool(2) as pool:
    for lo,hi,hh in pool.imap_unordered(scan,ranges):
        hits.extend(hh)
        if hh: print("fingerprint candidates",hh,flush=True)
Path("/work/seed_search_next.txt").write_text("500000000")
print("searched through 500000000; seconds",time.time()-t,"candidate count",len(hits))
print("validated initialization found",Path("/work/recovered_initialization.npz").exists())
