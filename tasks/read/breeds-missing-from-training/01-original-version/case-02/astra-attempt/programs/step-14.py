# WHY: Check additional explicit seed-generation mechanisms using only the seed recovered from weights.
import numpy as np, time, json
from pathlib import Path
seed=int(np.load("/work/recovered_seed.npy")[0,0])
start=time.time()
legacy=[]
for base in range(0,10_000_000,32768):
    n=min(32768,10_000_000-base)
    prev=np.arange(base,base+n,dtype=np.uint32)
    tmp=np.empty(n,np.uint32)
    first=np.empty((65,n),np.uint32);first[0]=prev
    for i in range(1,461):
        np.right_shift(prev,30,out=tmp)
        np.bitwise_xor(prev,tmp,out=prev)
        np.multiply(prev,np.uint32(1812433253),out=prev)
        np.add(prev,np.uint32(i),out=prev)
        if i<65:first[i]=prev
        if i>=397:
            k=i-397
            y=(first[k]&np.uint32(0x80000000))|(first[k+1]&np.uint32(0x7fffffff))
            y=prev^(y>>1)^((np.uint32(0)-(y&1))&np.uint32(0x9908b0df))
            y^=y>>11;y^=(y<<7)&np.uint32(0x9d2c5680)
            y^=(y<<15)&np.uint32(0xefc60000);y^=y>>18
            masked=y&np.uint32(0x3fffffff)
            for j in np.flatnonzero((masked==seed)|(masked==seed-1)):
                legacy.append((base+int(j),k,int(y[j])))
print("Legacy-root stream matches:",legacy)
print("Legacy search seconds:",round(time.time()-start,2))

pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
exact=[]
for root,pos,word in legacy:
    for high in (2**31-1,2**31,2**30,1_000_000_000):
        for low in (0,1):
            r=np.random.RandomState(root)
            pp=r.choice(7,4,replace=False);bits=r.randint(2,size=4)
            candidate_seed=int(r.randint(low,high))
            if candidate_seed==seed:
                exact.append((root,"subset_then_seed",low,high,
                              sorted(pairs[int(p)][int(b)] for p,b in zip(pp,bits))))
print("Exact legacy subset-then-seed matches:",exact)

keys={seed,seed+2**31,seed+(2**31-1)}
ssmatches=[];start=time.time()
for root in range(1_000_000):
    for spawn in ((),(0,)):
        words=np.random.SeedSequence(root,spawn_key=spawn).generate_state(8)
        hit=keys.intersection(words.tolist())
        if hit:
            ssmatches.append((root,spawn,words.tolist(),sorted(hit)))
print("SeedSequence matches:",ssmatches)
print("SeedSequence search seconds:",round(time.time()-start,2))
Path("/work/other_seed_conventions.json").write_text(json.dumps({
    "legacy":legacy,"legacy_exact":exact,"seedsequence":ssmatches}))
