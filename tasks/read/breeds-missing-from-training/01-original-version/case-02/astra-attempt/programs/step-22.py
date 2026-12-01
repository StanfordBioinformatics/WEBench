# WHY: Test explicit delayed RNG-seed constructions; these are numerical provenance hypotheses, not simulated photos.
import numpy as np, multiprocessing as mp, runpy, json, time
from pathlib import Path
m=runpy.run_path("/work/pcg_vector.py")
init,output=m["init"],m["output"]
seed=int(np.load("/work/recovered_seed.npy")[0,0])
MASK=(1<<128)-1;MULT=0x2360ed051fc65da44385df649fccf645
def advance_coeff(n):
    am,ap,cm,cp=1,0,MULT,1
    while n:
        if n&1:am,ap=(am*cm)&MASK,(ap*cm+cp)&MASK
        cp=(cp*(cm+1))&MASK;cm=(cm*cm)&MASK;n>>=1
    return am,ap
def mul128(lo,hi,const):
    ml=np.uint64(const&((1<<64)-1));mh=np.uint64(const>>64)
    m0=np.uint64(int(ml)&0xffffffff);m1=ml>>np.uint64(32)
    a=lo&np.uint64(0xffffffff);b=lo>>np.uint64(32)
    p=a*m0;t=b*m0+(p>>np.uint64(32))
    w=(t&np.uint64(0xffffffff))+a*m1
    upper=b*m1+(t>>np.uint64(32))+(w>>np.uint64(32))
    return lo*ml,hi*ml+lo*mh+upper
def at_word(state,pos):
    lo,hi,il,ih=state
    am,ap=advance_coeff(pos//2+1)
    l1,h1=mul128(lo,hi,am);l2,h2=mul128(il,ih,ap)
    ll=l1+l2;hh=h1+h2+(ll<l1).astype(np.uint64)
    v=output(ll,hh)
    return (v>>np.uint64(32)).astype(np.uint32) if pos&1 else (v&np.uint64(0xffffffff)).astype(np.uint32)
positions=(1511,3001,3005)
for root in (0,42,159145073):
    for pos in positions:
        ref=np.random.PCG64(root);ref.advance(pos//2)
        v=int(ref.random_raw())
        expected=(v>>32) if pos&1 else (v&0xffffffff)
        assert int(at_word(init([root]),pos)[0])==expected
print("Jump-ahead arithmetic checks passed.")
bounds=[(low,high) for high in (2**31-1,2**31,2**32-1,2**32,10**9,2**30) for low in (0,1)]
targets=set()
for low,high in bounds:
    span=high-low
    a=((seed-low)*2**32+span-1)//span
    b=((seed-low+1)*2**32+span-1)//span
    targets.update(range(a,b))
keys=np.array(sorted(targets),np.uint32)
def worker(interval):
    found=[]
    for base in range(interval[0],interval[1],32768):
        roots=np.arange(base,min(base+32768,interval[1]),dtype=np.uint64).astype(np.uint32)
        state=init(roots)
        for pos in positions:
            words=at_word(state,pos)
            for j in np.flatnonzero(np.isin(words,keys)):
                found.append((base+int(j),pos,int(words[j])))
    return found
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
ranking=json.loads(Path("/work/pair_structure_scores.json").read_text())
score={tuple(r["absent"]):r["score"] for r in ranking}
def verify(root,pos,word):
    rec=[]
    for low,high in bounds:
        r=np.random.default_rng(root)
        pp=list(map(int,r.choice(7,4,replace=False)))
        bits=list(map(int,r.random(4)<.5)) if pos==3005 else list(map(int,r.integers(2,size=4)))
        for _ in range(10):r.choice(200,150,replace=False,shuffle=(pos!=1511))
        if int(r.integers(low,high))!=seed:continue
        for ordered in (False,True):
            for ascending in (False,True):
                pplist=sorted(pp) if ordered else pp
                plist=[tuple(sorted(p)) for p in pairs] if ascending else pairs
                for rev in ((False,True) if pos==3005 else (False,)):
                    a=tuple(sorted(plist[p][b^int(rev)] for p,b in zip(pplist,bits)))
                    rec.append({"root":root,"position":pos,"low":low,"high":high,
                                "sorted_pairs":ordered,"ascending_members":ascending,
                                "reverse_coin":rev,"absent":list(a),"pair_score":score[a]})
    return rec
start=time.time();hits=[];records=[]
ranges=[(a,min(a+10_000_000,2**32)) for a in range(0,2**32,10_000_000)]
with mp.get_context("fork").Pool(2) as pool:
    for k,result in enumerate(pool.imap_unordered(worker,ranges),1):
        hits.extend(result)
        for hit in result:
            records.extend(verify(*hit))
        if k%100==0:print("Completed",k,"chunks, seconds",round(time.time()-start,1),flush=True)
records.sort(key=lambda r:r["pair_score"],reverse=True)
Path("/work/pcg_delayed_parent_search.json").write_text(json.dumps({"hits":hits,"records":records}))
print("Elapsed:",round(time.time()-start,2),"raw hits:",len(hits),"verified variants:",len(records))
seen=set()
for r in records:
    key=(r["root"],tuple(r["absent"]))
    if key in seen:continue
    seen.add(key)
    print(r)
    if len(seen)>=12:break
