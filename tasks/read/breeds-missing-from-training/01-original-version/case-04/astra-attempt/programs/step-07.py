# WHY: Benchmark a faster weight-only seed comparison and validate its screening stages using a known random-weight reference.
import numpy as np, time
helper = '''
import numpy as np
def candidates_fast(seeds,v):
    n=len(seeds)
    first=np.empty((181,n),dtype=np.uint32)
    x=np.asarray(seeds,dtype=np.uint32).copy()
    temp=np.empty_like(x)
    first[0]=x
    total=np.zeros(n)
    M=np.uint32(1812433253)
    def draw(k,x,first):
        y=(first[k]&np.uint32(0x80000000))|(first[k+1]&np.uint32(0x7fffffff))
        z=x^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        z^=z>>np.uint32(11)
        z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
        z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
        z^=z>>np.uint32(18)
        return (z&np.uint32(0xffffff)).astype(np.float64)/2**23-1
    for i in range(1,413):
        np.right_shift(x,30,out=temp)
        np.bitwise_xor(x,temp,out=temp)
        np.multiply(temp,M,out=temp)
        np.add(temp,i,out=x)
        if i<=180: first[i]=x
        if i>=397:
            k=i-397
            total+=v[k]*draw(k,x,first)
    keep=np.flatnonzero(total > .8*np.sqrt(np.sum(v[:16]**2)/3))
    if len(keep)==0: return np.empty(0,dtype=np.uint32),np.empty(0)
    seeds=seeds[keep]; x=x[keep]; first=first[:,keep]; total=total[keep]
    for i in range(413,442):
        x=M*(x^(x>>np.uint32(30)))+np.uint32(i)
        k=i-397
        total+=v[k]*draw(k,x,first)
    keep=np.flatnonzero(total/np.sqrt(15)>.25)
    if len(keep)==0: return np.empty(0,dtype=np.uint32),np.empty(0)
    seeds=seeds[keep]; x=x[keep]; first=first[:,keep]; total=total[keep]
    for i in range(442,577):
        x=M*(x^(x>>np.uint32(30)))+np.uint32(i)
        k=i-397
        total+=v[k]*draw(k,x,first)
    score=total/(4*np.sqrt(15))
    keep=np.flatnonzero(score>.4)
    return seeds[keep],score[keep]
'''
open("/work/weight_rng_fast.py","w").write(helper)
exec(helper)
raw=np.random.RandomState(123).randint(0,2**32,size=1440,dtype=np.uint32)
reference=((raw&np.uint32(0xffffff)).astype(np.float64)/2**23-1).reshape(32,45)
reference/=np.linalg.norm(reference,axis=1,keepdims=True)
hits,scores=candidates_fast(np.arange(10000,dtype=np.uint32),reference.ravel())
assert 123 in hits
print("Reference seed recovered:",hits,scores)
a=np.asarray(W["conv1_w"]).reshape(32,45)
a=a/np.linalg.norm(a,axis=1,keepdims=True)
v=a.ravel()
for batch in [4096,8192,16384,32768,65536]:
    t=time.time()
    nhit=0
    for lo in range(100000000,102000000,batch):
        hits,scores=candidates_fast(np.arange(lo,min(lo+batch,102000000),dtype=np.uint32),v)
        nhit+=len(hits)
    print("batch",batch,"seconds",time.time()-t,"hits",nhit)
