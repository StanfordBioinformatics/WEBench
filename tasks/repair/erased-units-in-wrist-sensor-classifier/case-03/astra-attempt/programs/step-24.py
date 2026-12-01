# WHY: Run the previously defined exact weight-fingerprint search after correcting the local Python module path.
import sys,os,time,json,multiprocessing as mp
import numpy as np
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
sys.path.insert(0,"/work")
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
