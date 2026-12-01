# WHY: Search initialization seeds by weight correlation, with independent verification on more weight entries.
import numpy as np, time, threading
from concurrent.futures import ThreadPoolExecutor
ns={};exec(compile(open("/work/seedscore.py").read(),"/work/seedscore.py","exec"),ns)
t=np.load("/work/seedscore_target.npy")
scale=(2**24)*np.linalg.norm(t)*np.sqrt(227/12)
tfull=W["W1"].ravel()[:1024].copy();tfull-=tfull.mean()
sfull=np.linalg.norm(tfull)*np.sqrt(1024/12)
stop=threading.Event(); records=[]; lock=threading.Lock()
def work(start,end):
    ncheck=0;best=(-1,None);matches=[];beg=time.time()
    for lo in range(start,end,1048576):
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
        if stop.is_set():break
    return (start,lo+n,ncheck,best,matches,time.time()-beg)
beg=time.time()
with ThreadPoolExecutor(max_workers=2) as ex:
    ans=list(ex.map(lambda rg:work(*rg),[(0,33554432),(33554432,67108864)]))
print("search result",ans,"wall seconds",time.time()-beg)
np.savez("/work/seed_search_progress.npz",end=np.array(67108864),records=np.array(str(ans)))
found=[m for a in ans for m in a[4]]
np.save("/work/seed_matches.npy",np.array(found).reshape(-1,3))
