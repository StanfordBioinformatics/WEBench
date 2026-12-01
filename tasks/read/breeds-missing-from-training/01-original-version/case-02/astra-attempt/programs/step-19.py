# WHY: Search parent RNG seeds whose explicit sampling pipelines reproduce the seed recovered from weights.
import numpy as np, multiprocessing as mp, runpy, time, json
from pathlib import Path
mod=runpy.run_path("/work/pcg_vector.py")
init,step,output=mod["init"],mod["step"],mod["output"]
seed=int(np.load("/work/recovered_seed.npy")[0,0])
bounds=[(low,high) for high in (2**31-1,2**31,2**32-1,2**32,10**9,2**30) for low in (0,1)]
values=set()
for low,high in bounds:
    span=high-low
    a=((seed-low)*2**32+span-1)//span
    b=((seed-low+1)*2**32+span-1)//span
    values.update(range(a,b))
keys=np.array(sorted(values),np.uint32)
def worker(interval):
    found=[]
    for base in range(interval[0],interval[1],32768):
        roots=np.arange(base,min(base+32768,interval[1]),dtype=np.uint64).astype(np.uint32)
        lo,hi,il,ih=init(roots)
        for k in range(6):
            lo,hi=step(lo,hi,il,ih)
            if k not in (0,3,5):continue
            v=output(lo,hi)
            words=(v&np.uint64(0xffffffff)).astype(np.uint32) if k==0 else (v>>np.uint64(32)).astype(np.uint32)
            for j in np.flatnonzero(np.isin(words,keys)):
                found.append((base+int(j),0 if k==0 else 2*k+1,int(words[j])))
    return interval,found
named=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
pairrank=json.loads(Path("/work/pair_structure_scores.json").read_text())
scores={tuple(r["absent"]):r["score"] for r in pairrank}
def verify(root,pos,word):
    out=[]
    scenarios=(("seed_first_integer",),("seed_first_float",)) if pos==0 else (
        (("subset_first_float",),) if pos==7 else (("subset_first_integer",),))
    for (scenario,) in scenarios:
        for low,high in bounds:
            r=np.random.default_rng(root)
            if scenario.startswith("seed_first"):
                proposed=int(r.integers(low,high))
            pp=list(map(int,r.choice(7,4,replace=False)))
            bits=list(map(int,r.integers(2,size=4))) if scenario.endswith("integer") else list(map(int,r.random(4)<.5))
            if scenario.startswith("subset_first"):
                proposed=int(r.integers(low,high))
            if proposed!=seed:continue
            for ordered in (False,True):
                selected=sorted(pp) if ordered else pp
                for ascending in (False,True):
                    pairlist=[tuple(sorted(p)) for p in named] if ascending else named
                    reversals=(False,True) if scenario.endswith("float") else (False,)
                    for reverse in reversals:
                        absent=tuple(sorted(pairlist[p][b^int(reverse)] for p,b in zip(selected,bits)))
                        out.append({"root":root,"position":pos,"scenario":scenario,"low":low,"high":high,
                                    "sorted_pairs":ordered,"ascending_members":ascending,"reverse_coin":reverse,
                                    "absent":list(absent),"pair_score":scores[absent]})
    return out
start=time.time();hits=[];records=[];completed=0
ranges=[(a,min(a+10_000_000,2**32)) for a in range(0,2**32,10_000_000)]
with mp.get_context("fork").Pool(2) as pool:
    for interval,result in pool.imap_unordered(worker,ranges):
        completed+=1;hits.extend(result)
        for hit in result:
            rec=verify(*hit);records.extend(rec)
            best=max(rec,key=lambda x:x["pair_score"]) if rec else None
            print("Parent hit:",hit,"best pair agreement:",best,flush=True)
        if completed%50==0:
            print("Completed chunks",completed,"elapsed",round(time.time()-start,1),flush=True)
records.sort(key=lambda x:x["pair_score"],reverse=True)
Path("/work/pcg_parent_search.json").write_text(json.dumps({"hits":hits,"records":records}))
print("Elapsed seconds:",round(time.time()-start,2),"raw hits:",len(hits),"verified variants:",len(records))
print("Top verified parent constructions:")
for r in records[:20]:print(r)
