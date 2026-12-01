# WHY: Extend the weight-only initialization fingerprint search; this does not evaluate the network.
import numpy as np,time
D=np.load("/work/source.npz")
row=13
offset=12*96+12+256*12+256+row*256
target=D["W3"][row]
tc=target-target.mean(); tn=np.linalg.norm(tc)
best=[]; matches=[]
t=time.time()
for seed in range(10000,1000000):
    r=np.random.RandomState(seed).randint(0,2**32,size=offset+256,dtype=np.uint32)
    z=(r[offset:]&np.uint32(0xffffff)).astype(np.float64)/2**24-.5
    score=float(z@tc/(tn*np.sqrt(256/12)))
    if len(best)<10 or score>best[-1][0]:
        best=sorted(best+[(score,seed)],reverse=True)[:10]
    if score>.7:
        matches.append((score,seed))
        print("MATCH",matches[-1],flush=True)
        break
print("Best",best,"matches",matches,"seconds",time.time()-t)
np.save("/work/seed_broad.npy",np.array(best))
