# WHY: Test RNG-generated structural masks against weight-derived patterns only; this neither runs nor fits a neural network.
import numpy as np, time
p=np.load("/work/weight_mask_patterns.npz")
names=p.files
Q=np.zeros((128,len(names)),dtype=np.int16)
for j,k in enumerate(names): Q[p[k],j]=1
tot=Q.sum(0)
best={k:(-1,None) for k in names}
hits=[]
start=time.time()
for seed in range(100000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=4*127,dtype=np.uint32).reshape(4,127).tolist()
    for draw in range(4):
        pool=list(range(128))
        for i,r in enumerate(raw[draw][:64]):
            j=i+r%(128-i)
            pool[i],pool[j]=pool[j],pool[i]
        counts=Q[pool[:64]].sum(0)
        for j,k in enumerate(names):
            n=int(max(counts[j],tot[j]-counts[j]))
            if n>best[k][0]:
                best[k]=(n,(seed,draw,bool(counts[j]>=tot[j]-counts[j])))
            if n>=tot[j]-2:
                hits.append((k,n,seed,draw,bool(counts[j]>=tot[j]-counts[j]),pool[:64]))
print("Best matches",best,"seconds",time.time()-start)
for hit in hits: print("STRONG MATCH",hit)
import json
with open("/work/rng_mask_matches.json","w") as f:
    json.dump({"best":best,"hits":hits},f)
