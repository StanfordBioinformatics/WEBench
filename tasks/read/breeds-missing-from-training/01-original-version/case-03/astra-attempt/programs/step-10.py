# WHY: Search RNG streams for the recovered initialization seed, to test a possible master-seed relationship using arithmetic only.
import numpy as np, time
seed=733823291
# A Generator.integers draw bounded by 2**31 or 2**31-1 maps these raw words to the model seed.
targets=set()
for high in [2**31,2**31-1,1000000000,1000000007]:
    lo=(seed*2**32+high-1)//high
    hi=((seed+1)*2**32+high-1)//high
    targets.update(range(lo,hi))
targets.add(seed)
targets.add(seed+2**31) # legacy RandomState masking for a 31-bit bounded draw
target_arr=np.array(sorted(targets),dtype=np.uint32)
start=time.time(); hits=[]
ranges=[(0,1000000),(20200101,20270101)]
for lo,hi in ranges:
    for master in range(lo,hi):
        rng=np.random.default_rng(master)
        words=rng.bit_generator.random_raw(32).view(np.uint32)
        idx=np.flatnonzero(np.isin(words,target_arr))
        for j in idx:
            hits.append((master,int(j),int(words[j])))
print("raw-word targets:",target_arr.tolist())
print("master-seed stream matches:",hits)
print("elapsed:",time.time()-start)
np.savez("/work/master_seed_search.npz",hits=np.array(hits,dtype=np.int64))
