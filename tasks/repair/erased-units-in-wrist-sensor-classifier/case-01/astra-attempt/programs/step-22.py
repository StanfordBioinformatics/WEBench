# WHY: Exhaust the remaining initialization-seed space using stored-weight correlations only.
import numpy as np, time, threading
from concurrent.futures import ThreadPoolExecutor
ns={};exec(compile(open("/work/seedscore_avx.py").read(),"/work/seedscore_avx.py","exec"),ns)
t=np.load("/work/seedscore_target.npy")
scale=(2**24)*np.linalg.norm(t)*np.sqrt(227/12)
tfull=W["W1"].ravel()[:1024].copy();tfull-=tfull.mean()
sfull=np.linalg.norm(tfull)*np.sqrt(1024/12)
stop=threading.Event()
def work(start,end,worker):
    ncheck=0;best=(-1,None);matches=[];beg=time.time()
    for block,lo in enumerate(range(start,end,1048576)):
        n=min(1048576,end-lo)
        vals=ns["scores"](lo,n,t)/scale
        inds=np.flatnonzero(vals>.22)
        for ix in inds:
            seed=lo+int(ix);ncheck+=1
            rr=np.random.RandomState(seed).randint(0,2**32,size=1024,dtype=np.uint32)
            u=(rr&np.uint32(0xffffff)).astype(float)/2**24-.5
            sc=float(u@tfull/sfull)
            if sc>best[0]:best=(sc,seed)
            if sc>.24:
                rr=np.random.RandomState(seed).randint(0,2**32,size=41296,dtype=np.uint32)
                ci=((rr[36176:].reshape(320,16)[:,[2,4]]&np.uint32(0xffffff)).astype(float)/2**24-.5)*.5
                mse=float(np.mean((ci-W["W3"][:,[2,4]])**2))
                matches.append((seed,sc,mse))
                if mse<.003:stop.set()
        if block%128==0 or stop.is_set():
            np.savez(f"/work/seed_progress_{worker}.npz",start=start,end=lo+n,
                     checks=ncheck,best=np.array(best),matches=np.array(matches).reshape(-1,3))
        if stop.is_set():break
    return (start,lo+n,ncheck,best,matches,time.time()-beg)
beg=time.time()
with ThreadPoolExecutor(max_workers=2) as ex:
    jobs=[ex.submit(work,67108864,2147483648,0),ex.submit(work,2147483648,4294967296,1)]
    ans=[j.result() for j in jobs]
print("search result",ans,"wall seconds",time.time()-beg)
found=[m for a in ans for m in a[4]]
np.save("/work/seed_matches.npy",np.array(found).reshape(-1,3))
np.savez("/work/full_seed_search.npz",records=np.array(str(ans)),seconds=time.time()-beg)
