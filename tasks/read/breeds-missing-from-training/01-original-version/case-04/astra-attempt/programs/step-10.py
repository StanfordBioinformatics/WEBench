# WHY: Test explicit parent-RNG hypotheses for the recovered weight-initialization seed; this uses RNG arithmetic and weights, not network outputs.
import numpy as np, time
target=717662640
bounds=[(0,2**31-1),(0,2**31),(1,2**31-1),(1,2**31),
        (0,10**9),(1,10**9),(0,2**32-1),(0,2**32)]
raw_to_bounds={}
for low,high in bounds:
    span=high-low
    yy=target-low
    rlo=(yy*2**32+span-1)//span
    rhi=((yy+1)*2**32+span-1)//span
    for r in range(rlo,rhi):
        # Exclude Lemire rejection values.
        if (r*span)%2**32 >= (2**32-span)%span:
            raw_to_bounds.setdefault(r,[]).append((low,high))
wanted=np.asarray(sorted(raw_to_bounds),dtype=np.uint32)
print("Candidate raw words:",len(wanted))
start=time.time()
matches=[]
batch=4096
for lo in range(0,1000000,batch):
    hi=min(lo+batch,1000000)
    rr=np.asarray([np.random.PCG64(s).random_raw(16) for s in range(lo,hi)],dtype=np.uint64)
    words=np.empty((hi-lo,32),dtype=np.uint32)
    words[:,0::2]=(rr&np.uint64(0xffffffff)).astype(np.uint32)
    words[:,1::2]=(rr>>np.uint64(32)).astype(np.uint32)
    hit=np.isin(words,wanted)
    for i,j in np.argwhere(hit):
        r=int(words[i,j])
        matches.append((lo+int(i),int(j),r,raw_to_bounds[r]))
print("seconds",time.time()-start)
print("Parent-seed candidates:",matches)
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
for parent,j,word,possibilities in matches:
    for low,high in possibilities:
        r=np.random.default_rng(parent)
        before=int(r.integers(low,high))
        r=np.random.default_rng(parent)
        pp=r.choice(7,4,replace=False); sides=r.integers(0,2,4)
        after=int(r.integers(low,high))
        absent=[pairs[int(p)][int(b)] for p,b in zip(pp,sides)]
        print("parent",parent,"raw position",j,"bounds",(low,high),
              "first integer",before,"after selection",after,"absent",absent)
np.save("/work/parent_seed_candidates.npy",np.asarray([(m[0],m[1],m[2]) for m in matches],dtype=np.int64).reshape(-1,3))
