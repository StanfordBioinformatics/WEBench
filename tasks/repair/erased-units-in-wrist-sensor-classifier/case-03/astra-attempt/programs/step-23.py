# WHY: Search the finite 32-bit initialization-seed space using exact weight fingerprints; all computations are RNG and weight comparisons.
from pathlib import Path
import numpy as np,time,os,json
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing as mp
worker=r'''
import numpy as np,time,os
from seed_filter_numpy import filter_batch
def search_range(args):
    lo,hi,deadline=args
    mz=np.load("/work/mt_jump_masks.npz");m=mz["masks"];pos=int(mz["pos"])
    z=np.load("/work/weights.npz");row=int(np.load("/work/init_dead_rows.npy")[0])
    key=np.rint((z["W3"][row]+.25)*2**25).astype(np.uint32);target=int(key[0])
    start=time.time();tested=0;collisions=0;found=None
    batch=131072
    for begin in range(lo,hi,batch):
        if time.time()>deadline or os.path.exists("/work/init_seed_match.npz"):break
        n=min(batch,hi-begin)
        seeds=np.arange(n,dtype=np.uint32)+np.uint32(begin)
        candidates=filter_batch(seeds,m,target,first=4)
        tested+=n;collisions+=len(candidates)
        for seed in candidates:
            seed=int(seed)
            raw=np.random.RandomState(seed).randint(0,2**32,size=pos+16,dtype=np.uint32)
            if np.array_equal(raw[pos:pos+16]&np.uint32(0xffffff),key):
                found=seed
                np.savez("/work/init_seed_match.npz",seed=np.array(seed,dtype=np.uint64),offset=np.array(0))
                break
        if found is not None:break
    return {"lo":lo,"hi":hi,"tested":tested,"first_word_matches":collisions,"seed":found,"seconds":time.time()-start}
'''
Path("/work/seed_search_worker.py").write_text(worker)
from seed_search_worker import search_range
start=time.time();deadline=start+2400
chunk=64_000_000;nextlo=1_010_000;limit=2**32
records=[]
if os.path.exists("/work/init_seed_match.npz"):
    print("Existing exact match",dict(np.load("/work/init_seed_match.npz")))
else:
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context("fork")) as pool:
        futures={}
        for _ in range(2):
            hi=min(nextlo+chunk,limit)
            futures[pool.submit(search_range,(nextlo,hi,deadline))]=(nextlo,hi);nextlo=hi
        while futures:
            done,_=wait(futures,return_when=FIRST_COMPLETED)
            for f in done:
                futures.pop(f)
                rec=f.result();records.append(rec)
                print(rec,flush=True)
            with open("/work/seed_search_progress.json","w") as f:json.dump(records,f)
            stop=os.path.exists("/work/init_seed_match.npz") or time.time()>deadline
            if not stop:
                while len(futures)<2 and nextlo<limit:
                    hi=min(nextlo+chunk,limit)
                    futures[pool.submit(search_range,(nextlo,hi,deadline))]=(nextlo,hi);nextlo=hi
print("elapsed",time.time()-start,"tested",sum(r["tested"] for r in records))
if os.path.exists("/work/init_seed_match.npz"):
    print("EXACT MATCH",dict(np.load("/work/init_seed_match.npz")))
else:
    print("No exact match in searched ranges.")
