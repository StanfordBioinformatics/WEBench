# WHY: Identify the source initialization by matching untouched weight entries to generated initialization tensors.
import numpy as np, time
S=np.load("/work/source.npz")
# Standard PyTorch Linear initialization order: W1,b1,W2,b2,W3,b3,W4,b4.
off3=12*96+12+256*12+256
positions=np.array([off3+46,off3+138,off3+256+46])
wanted=np.rint((S["W3"].ravel()[positions-off3]+.0625)*2**27).astype(np.uint32)
print("positions",positions,"low24 targets",wanted)
ranges=[(10000,1000000),(20200000,20300000)]
hits=[]; best=(-1,None); t=time.time()
target=S["W2"].ravel()[:512].copy();target-=target.mean();target/=np.linalg.norm(target)
for lo,hi in ranges:
    for seed in range(lo,hi):
        r=np.random.RandomState(seed).randint(0,2**32,size=int(positions[-1])+1,dtype=np.uint32)
        if (r[positions[0]]&0xffffff)==wanted[0]:
            matches=((r[positions]&0xffffff)==wanted).sum()
            hits.append((seed,int(matches)))
            if matches==len(positions):
                print("EXACT INITIALIZATION MATCH",seed)
                np.save("/work/source_seed.npy",np.array(seed))
                break
        if seed<1000000:
            z=(r[1164:1164+512]&0xffffff).astype(float)/2**24-.5
            score=z@target/np.linalg.norm(z)
            if score>best[0]:best=(score,seed)
    else:
        print("finished",lo,hi,"elapsed",time.time()-t)
        continue
    break
print("hits",hits,"best W2 correlation",best,"seconds",time.time()-t)
