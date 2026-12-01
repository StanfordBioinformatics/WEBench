# WHY: Check two remaining common seed-derivation mechanisms before committing
# to the direct-seed selection hypothesis.
import numpy as np, random, time
target=344599067
wanted={target,target+2**31,target+2**31-1}
for k in range(1,5):
    if target+k*10**9<2**32:wanted.add(target+k*10**9)
wanted_np=np.array(sorted(wanted),dtype=np.uint32)
raw={target,target+1,2*target,2*target+1,2*target+2,target+2**31}
for upper in (10**9,10**9+1):
    lo=(target*2**32+upper-1)//upper
    hi=((target+1)*2**32+upper-1)//upper
    raw.update(range(lo,hi))
seeds=list(range(100000))
seeds += [123456,1234567,12345678,123456789,314159,271828,8675309,
          0xdeadbeef,0xc0ffee]
seeds += [y*10000+m*100+d for y in (2023,2024,2025,2026)
          for m in range(1,13) for d in range(1,32)]
hits=[];st=time.time()
for seed in sorted(set(seeds)):
    rng=random.Random(seed)
    for j in range(32):
        v=rng.getrandbits(32)
        if v in raw:hits.append(("python",seed,j,v))
    for spawn_key in ((),(0,),(1,)):
        a=np.random.SeedSequence(seed,spawn_key=spawn_key).generate_state(4)
        ix=np.flatnonzero(np.isin(a,wanted_np))
        for j in ix:
            hits.append(("SeedSequence",seed,spawn_key,int(j),int(a[j])))
print("Additional parent matches:",hits)
print("Seconds:",time.time()-st)
np.savez("/work/final_parent_scan.npz",matches=np.array([repr(x) for x in hits]))
