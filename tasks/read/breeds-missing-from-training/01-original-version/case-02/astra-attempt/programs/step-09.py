# WHY: Broaden a weight-only initialization search; independent filters reject accidental matches.
import numpy as np, runpy, multiprocessing as mp, time, json
from pathlib import Path
scan=runpy.run_path("/work/seed_scan_numpy.py")["scan"]
full=np.asarray(W["conv1_w"]).copy()
full-=full.mean(axis=(2,3),keepdims=True)
target=np.asarray(W["conv1_w"])[0].copy()
def worker(bounds):
    hits=scan(bounds[0],bounds[1],target,batch=32768)
    validated=[]
    for seed,off,first_corr in hits:
        raw=np.random.RandomState(seed).randint(0,2**32,off+1440,dtype=np.uint32)
        u=((raw[off:]&0xffffff).astype(float)/2**24-.5).reshape(32,3,3,5)
        u-=u.mean(axis=(2,3),keepdims=True)
        cor=(u*full).sum(axis=(1,2,3))/(
            np.linalg.norm(u.reshape(32,-1),axis=1)*np.linalg.norm(full.reshape(32,-1),axis=1))
        validated.append((seed,off,first_corr,float(cor[1:].mean())))
    return bounds,validated
start=time.time()
ranges=[(lo,min(lo+10_000_000,512_000_000)) for lo in range(32_000_000,512_000_000,10_000_000)]
done=[];found=[]
with mp.get_context("fork").Pool(2) as pool:
    for bounds,hits in pool.imap_unordered(worker,ranges):
        done.append(bounds)
        for hit in hits:
            print("Candidate and held-out mean correlation:",hit,flush=True)
            if hit[3]>.4:found.append(hit)
        if found:
            pool.terminate()
            break
print("Elapsed:",round(time.time()-start,2),"completed chunks:",len(done))
print("Validated seeds:",found)
Path("/work/search_32_512m.json").write_text(json.dumps({"completed":done,"found":found}))
if found:
    np.save("/work/recovered_seed.npy",np.asarray(found))
