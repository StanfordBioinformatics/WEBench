# WHY: Search exact untouched weight values for initialization streams with potentially large unknown offsets.
import numpy as np,time
D=np.load("/work/source.npz")
ints=np.rint((D["W3"][:,61]+.0625)*2**27).astype(np.uint32)
print("Exact low24 words",ints[:8])
seeds=list(range(10000))+[12345,31415,54321,65536,99999,100000,104729,123456,1234567,202401,202501,20240101,20250101,20250301,20260101,0xC0FFEE,0xDEADBEEF,0xBAD5EED]
matches=[]
t=time.time()
for seed in seeds:
    r=np.random.RandomState(seed).randint(0,2**32,size=1020000,dtype=np.uint32)
    low=r & np.uint32(0xffffff)
    ix=np.flatnonzero(low[:-1280]==ints[0])
    for k in ix:
        if np.array_equal(low[k+np.arange(6)*256],ints[:6]):
            matches.append((seed,int(k),int(k-61)))
            print("MATCH",matches[-1],flush=True)
    if matches: break
print("Matches",matches,"seconds",time.time()-t)
np.save("/work/exact_seed_matches.npy",np.array(matches,dtype=np.int64).reshape(-1,3))
