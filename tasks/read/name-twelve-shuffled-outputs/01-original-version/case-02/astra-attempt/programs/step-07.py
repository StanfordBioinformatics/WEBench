# WHY: Implement and benchmark a staged comparison of candidate initializations with existing weights.
import numpy as np, time
code = r'''
import numpy as np
M=np.uint32(1812433253)
def seed_scores(seeds, target):
    seeds=np.asarray(seeds,dtype=np.uint32)
    n=len(target); N=len(seeds)
    early=np.empty((n+1,N),dtype=np.uint32)
    s=seeds.copy(); early[0]=s
    tmp=np.empty_like(s)
    for i in range(1,397):
        np.right_shift(s,30,out=tmp)
        np.bitwise_xor(s,tmp,out=s)
        np.multiply(s,M,out=s)
        np.add(s,np.uint32(i),out=s)
        if i<=n: early[i]=s
    score=np.zeros(N,dtype=np.float32)
    target=np.asarray(target,dtype=np.float32)
    for k in range(n):
        np.right_shift(s,30,out=tmp)
        np.bitwise_xor(s,tmp,out=s)
        np.multiply(s,M,out=s)
        np.add(s,np.uint32(397+k),out=s)
        z=s^(((early[k]&np.uint32(0x80000000))|(early[k+1]&np.uint32(0x7fffffff)))>>np.uint32(1))^((early[k+1]&np.uint32(1))*np.uint32(0x9908b0df))
        z^=z>>np.uint32(11)
        z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
        z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
        z^=z>>np.uint32(18)
        score+=((z&np.uint32(0xffffff)).astype(np.float32)/np.float32(8388608.)-np.float32(1.))*target[k]
    return score/np.float32(np.sqrt(n/3.)*np.linalg.norm(target))
def search_range(start,stop,batch=32768):
    w=np.load("/work/weights.npz")
    a=w["conv1_w"].reshape(32,45)
    target=(a/np.linalg.norm(a,axis=1,keepdims=True)).ravel()
    rs=np.random.RandomState(0)
    hits=[]
    screened=0
    for low in range(start,stop,batch):
        seeds=np.arange(low,min(low+batch,stop),dtype=np.uint64).astype(np.uint32)
        c=seed_scores(seeds,target[:16])
        seeds=seeds[c>.45]
        if len(seeds)==0: continue
        c=seed_scores(seeds,target[:128])
        seeds=seeds[c>.40]
        screened+=len(seeds)
        for seed in seeds:
            rs.seed(int(seed))
            raw=rs.randint(0,2**32,size=1440,dtype=np.uint32)
            v=(raw&np.uint32(0xffffff)).astype(float)/8388608.-1.
            corr=float(v@target/(np.linalg.norm(v)*np.linalg.norm(target)))
            if corr>.22: hits.append((int(seed),corr))
    return start,stop,hits,screened
'''
open("/work/init_search.py","w").write(code)
exec(code)
T=W["conv1_w"].reshape(32,45)
T=(T/np.linalg.norm(T,axis=1,keepdims=True)).ravel()
for batch in [8192,16384,32768,65536,131072]:
    t=time.time()
    for start in range(0,1048576,batch):
        seed_scores(np.arange(start,start+batch,dtype=np.uint32),T[:16])
    print("batch",batch,"seconds per million",time.time()-t)
t=time.time()
print("initial search",search_range(0,2**24))
print("search seconds",time.time()-t)
