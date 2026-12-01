# WHY: Extend the exact weight-initialization seed search without running the network.
import numpy as np,time
w=np.load("/work/source_weights.npz")
sig=np.rint((w["W3"][124]+.25)*2**25).astype(np.uint32)
offset=36176+124*16
ranges=[range(20000,300000),range(20200101,20261332)]
start=time.time(); found=[]
for seeds in ranges:
    for seed in seeds:
        raw=np.random.RandomState(seed).randint(0,2**32,size=offset+16,dtype=np.uint32)
        if (raw[offset]&0xffffff)==sig[0] and np.array_equal(raw[offset:offset+16]&0xffffff,sig):
            found.append((int(seed),0))
            print("EXACT MATCH seed",seed)
            break
    if found: break
print("seconds",time.time()-start,"found",found)
np.savez("/work/seed_search_extended.npz",matches=np.array(found,dtype=np.int64).reshape(-1,2))
