# WHY: Run a validated vectorized initialization-fingerprint search without requiring a compiler or network evaluation.
import numpy as np,time
from pathlib import Path
src=r'''
import numpy as np
def first_pair(seeds):
    a=np.asarray(seeds,dtype=np.uint32)
    b=(a^(a>>np.uint32(30)))*np.uint32(1812433253)+np.uint32(1)
    c=(b^(b>>np.uint32(30)))*np.uint32(1812433253)+np.uint32(2)
    x=c.copy()
    tmp=np.empty_like(x)
    for i in range(3,398):
        np.right_shift(x,np.uint32(30),out=tmp)
        np.bitwise_xor(x,tmp,out=x)
        np.multiply(x,np.uint32(1812433253),out=x)
        np.add(x,np.uint32(i),out=x)
    def out(a,b,x):
        y=(a&np.uint32(0x80000000))|(b&np.uint32(0x7fffffff))
        z=x^(y>>np.uint32(1))^((b&np.uint32(1))*np.uint32(0x9908b0df))
        z^=z>>np.uint32(11)
        z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
        z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
        z^=z>>np.uint32(18)
        return z&np.uint32(0xffffff)
    u=out(a,b,x)
    x=(x^(x>>np.uint32(30)))*np.uint32(1812433253)+np.uint32(398)
    v=out(b,c,x)
    return u,v
def scan(lo,hi,target,tol=3e-6,batch=65536):
    L=int(np.floor((target-tol)*28*8388608)); H=int(np.ceil((target+tol)*28*8388608))
    matches=[]
    for start in range(lo,hi,batch):
        seeds=np.arange(start,min(hi,start+batch),dtype=np.uint32)
        u,v=first_pair(seeds)
        d=u.astype(np.int32)-v.astype(np.int32)
        matches.extend(seeds[(d>=L)&(d<=H)].tolist())
    return np.array(matches,dtype=np.uint32)
def rank(seeds,A):
    p=np.array([0,1,2,27,28,55,756,783])
    obs=A[:,p]-A[:,[0]]
    result=[]
    for seed in seeds:
        r=np.random.RandomState(int(seed)).randint(0,2**32,size=12*784+12,dtype=np.uint32)
        ini=((r[:12*784].reshape(12,784)[:,p]&0xffffff).astype(float)/2**24*2-1)/28
        er=np.abs(ini-ini[:,[0]]-obs)[:,1:]
        count=int(np.sum(er<1e-5))
        row2=int(np.sum(np.max(er[:,:2],axis=1)<1e-5))
        if count>=3 or row2>=1:
            result.append((row2,count,int(seed),float(np.median(er))))
    return sorted(result,reverse=True)
'''
Path("/work/seed_numpy.py").write_text(src)
exec(src)
ids=np.array([0,42,93417,4294967295],dtype=np.uint32)
u,v=first_pair(ids)
expected=np.array([np.random.RandomState(int(i)).randint(0,2**32,2,dtype=np.uint32)&0xffffff for i in ids])
print("generator validation",np.array_equal(np.stack([u,v],1),expected))
A=np.load("/work/source.npz")["W1"]
target=float(A[0,0]-A[0,1])
t=time.time()
seeds=scan(0,10000000,target)
print("elapsed",time.time()-t,"matches",len(seeds))
np.save("/work/seeds_10m.npy",seeds)
print("multicorner matches",rank(seeds,A)[:30])
