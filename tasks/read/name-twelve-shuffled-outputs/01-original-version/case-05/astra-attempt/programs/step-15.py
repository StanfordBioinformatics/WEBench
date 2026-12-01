# WHY: Benchmark an exact early-draw MT19937 weight-fingerprint screen without evaluating any network.
import numpy as np,time
code=r'''
import numpy as np
def early_score(seeds,target):
    seeds=np.asarray(seeds,dtype=np.uint32)
    n=len(target)
    assert n<227
    early=np.empty((n+1,len(seeds)),np.uint32)
    x=seeds.copy();tmp=np.empty_like(x);early[0]=x
    for i in range(1,397):
        np.right_shift(x,np.uint32(30),out=tmp)
        np.bitwise_xor(x,tmp,out=tmp)
        np.multiply(tmp,np.uint32(1812433253),out=x)
        np.add(x,np.uint32(i),out=x)
        if i<=n:early[i]=x
    dot=np.zeros(len(seeds),np.float64)
    sq=np.zeros(len(seeds),np.float64)
    for j in range(n):
        i=j+397
        np.right_shift(x,np.uint32(30),out=tmp)
        np.bitwise_xor(x,tmp,out=tmp)
        np.multiply(tmp,np.uint32(1812433253),out=x)
        np.add(x,np.uint32(i),out=x)
        y=(early[j]&np.uint32(0x80000000))|(early[j+1]&np.uint32(0x7fffffff))
        z=x^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        z^=z>>np.uint32(11)
        z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
        z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
        z^=z>>np.uint32(18)
        f=(z&np.uint32(0xffffff)).astype(np.float64)/16777216.-.5
        dot+=f*target[j];sq+=f*f
    return dot/np.sqrt(sq)
'''
open("/work/mt_early.py","w").write(code)
exec(code)
C=np.asarray(W["conv1_w"]).reshape(32,-1)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
tgt=C.ravel()[:64].copy();tgt-=tgt.mean();tgt/=np.linalg.norm(tgt)
ss=np.array([0,1234,99999],np.uint32)
got=early_score(ss,tgt)
expected=[]
for s in ss:
    r=np.random.RandomState(int(s)).randint(0,2**32,64,dtype=np.uint32)
    f=(r&0xffffff).astype(float)/2**24-.5
    expected.append(f@tgt/np.linalg.norm(f))
print("exact screen check:",np.max(np.abs(got-expected)))
for batch in [4096,16384,65536]:
    t=time.time()
    for start in range(0,1000000,batch):
        sc=early_score(np.arange(start,min(start+batch,1000000),dtype=np.uint32),tgt)
    print("batch",batch,"million seeds seconds",time.time()-t)
