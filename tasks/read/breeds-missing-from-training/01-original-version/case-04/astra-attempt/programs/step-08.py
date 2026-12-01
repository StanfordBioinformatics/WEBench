# WHY: Search random-initialization hypotheses against weights only, with a time limit and independent cross-layer verification.
import numpy as np, time
exec(open("/work/weight_rng_fast.py").read())
a=np.asarray(W["conv1_w"]).reshape(32,45)
a=a/np.linalg.norm(a,axis=1,keepdims=True)
v=a.ravel()
timings=[]
for batch in [65536,131072,262144,524288]:
    t=time.time()
    for lo in range(102000000,103000000,batch):
        candidates_fast(np.arange(lo,min(lo+batch,103000000),dtype=np.uint32),v)
    timings.append((time.time()-t,batch))
print("Benchmark seconds/batch:",timings,flush=True)
batch=min(timings)[1]
t=time.time()
matches=[]
hits_count=0
lo=102000000
end=2**32
while lo<end and time.time()-t<800:
    hi=min(lo+batch,end)
    seeds=np.arange(lo,hi,dtype=np.uint64).astype(np.uint32)
    hits,scores=candidates_fast(seeds,v)
    hits_count+=len(hits)
    for ss,pre in zip(hits,scores):
        seed=int(ss)
        raw=np.random.RandomState(seed).randint(0,2**32,size=1440,dtype=np.uint32)
        u=(raw&np.uint32(0xffffff)).astype(np.float64)/2**23-1
        score=float(v@u/(32*np.sqrt(15)))
        if score>.25:
            matches.append((score,seed,float(pre)))
    lo=hi
    if matches: break
print("Batch chosen:",batch,"seconds:",time.time()-t)
print("Next seed:",lo,"prefix hits:",hits_count)
print("Full matches:",matches)
for score,seed,pre in matches:
    raw=np.random.RandomState(seed).randint(0,2**32,size=40000,dtype=np.uint32)
    u=(raw&np.uint32(0xffffff)).astype(np.float64)/2**23-1
    z=np.asarray(W["conv2_w"]).reshape(64,-1)
    z=z/np.linalg.norm(z,axis=1,keepdims=True)
    for off in [1440,1472]:
        b=u[off:off+z.size].reshape(z.shape)
        cos=np.sum(z*b,axis=1)/np.linalg.norm(b,axis=1)
        print("conv2 seed/offset/mean cosine:",seed,off,float(cos.mean()))
np.savez("/work/seed_search_progress.npz",next_seed=np.asarray(lo),batch=np.asarray(batch),matches=np.asarray(matches))
