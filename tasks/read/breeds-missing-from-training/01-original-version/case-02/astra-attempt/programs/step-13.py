# WHY: Test explicit parent-RNG hypotheses for the seed recovered from weights.
import numpy as np, random, time, json
from pathlib import Path
seed=int(np.load("/work/recovered_seed.npy")[0,0])
targets=set()
for high in (2**31-1,2**31,2**32-1,2**32,1_000_000_000,2**30):
    for low in (0,1):
        span=high-low
        a=((seed-low)*2**32+span-1)//span
        b=((seed-low+1)*2**32+span-1)//span
        targets.update(range(a,b))
# Include legacy masking-based bounded-integer generation.
for x in (seed,seed-1):
    for k in range(4):
        targets.add(x+k*2**30)
keys=np.array(sorted(x for x in targets if 0<=x<2**32),dtype=np.uint32)
common=list(range(100))+[123,256,512,777,1000,1024,1234,1337,1729,2020,2021,2022,2023,
    2024,2025,2026,2048,3141,4096,4242,4321,5000,8192,9001,9999,10000,12345,
    16384,20240,20250,31415,32768,42424,54321,65536,100000,123456,202400,
    202500,202600,271828,314159,424242,999999,1000000,20240101,20250101,20260101]
found=[];start=time.time()
for root in common:
    words=np.random.default_rng(root).bit_generator.random_raw(250_000).view(np.uint32)
    mask=np.isin(words,keys)
    for pos in np.flatnonzero(mask):
        found.append(("PCG64",root,int(pos),int(words[pos])))
    words=np.random.RandomState(root).randint(0,2**32,500_000,dtype=np.uint32)
    mask=np.isin(words,keys)
    for pos in np.flatnonzero(mask):
        found.append(("MT19937",root,int(pos),int(words[pos])))
print("Long-stream matches:",found)
print("Seconds:",round(time.time()-start,2))
Path("/work/common_root_long_matches.json").write_text(json.dumps(found))
