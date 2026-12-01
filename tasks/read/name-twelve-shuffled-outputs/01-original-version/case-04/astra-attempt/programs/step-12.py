# WHY: Search initialization seeds by weight correlation, with full-layer verification of preliminary matches.
import numpy as np, time, heapq
exec(open("/work/seed_math.py").read())
target=np.load("/work/seed_target.npy")
a=np.asarray(W["conv1_w"]).reshape(32,45)
a=a/np.linalg.norm(a,axis=1,keepdims=True)
whole=a.ravel(); whole_norm=np.linalg.norm(whole)
start_seed=1048576
stop_seed=2**29
batch=262144
best=[]; verified=0; found=None; begin=time.time()
for base in range(start_seed,stop_seed,batch):
    seeds=np.arange(base,min(base+batch,stop_seed),dtype=np.uint32)
    scores=partial_scores(seeds,target)
    for seed in seeds[scores>3.5]:
        seed=int(seed)
        raw=np.random.RandomState(seed).randint(0,2**32,1440,dtype=np.uint32)
        x=(raw&0xffffff).astype(np.float64)/16777216.0-0.5
        score=float(x@whole/(np.linalg.norm(x)*whole_norm))
        verified+=1
        item=(score,seed)
        if len(best)<20: heapq.heappush(best,item)
        elif score>best[0][0]: heapq.heapreplace(best,item)
        if score>0.25:
            found=(score,seed)
            np.save("/work/recovered_seed.npy",np.array([seed],dtype=np.uint64))
            break
    if found is not None: break
next_seed=min(base+batch,stop_seed)
np.savez("/work/prng_search_state.npz",next_seed=np.array([next_seed],dtype=np.uint64),
         best=np.array(sorted(best,reverse=True)),found=np.array(found if found else []))
print("Searched through:",next_seed,"verified candidates:",verified)
print("Best full-layer matches:",sorted(best,reverse=True)[:10])
print("Strong match:",found,"seconds:",time.time()-begin)
