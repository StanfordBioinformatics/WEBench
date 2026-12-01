# WHY: Search for initialization matches in surviving weight entries, without network execution.
import numpy as np, time
D=np.load("/work/source_weights.npz")
C=D["W3"]
for j in range(16):
    z=C[:,j]*2**25
    print(j,"initial-grid fraction",np.mean(z==np.round(z)),"within initial range",np.mean(abs(C[:,j])<=.25))
t=time.time()
idx=(36176+np.arange(320)*16+10).astype(int)
obs=C[:,10]
best=[]
for seed in range(10000):
    r=np.random.RandomState(seed).randint(0,2**32,size=41296,dtype=np.uint32)
    pred=(r[idx]&0xffffff).astype(np.float64)/2**25-.25
    exact=np.sum(pred==obs)
    if exact>=2:
        best.append((seed,int(exact),float(np.corrcoef(pred,obs)[0,1])))
        print("match",best[-1])
        if exact>=10:
            np.save("/work/init_raw.npy",r)
            np.save("/work/init_seed.npy",np.array(seed))
            break
print("seconds",time.time()-t,"matches",best)
