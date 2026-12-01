# WHY: Compare retained weight columns to candidate initialization sequences; this uses weights only.
import numpy as np, time
D=np.load("/work/source_weights.npz")
C=D["W3"]
idx=(36176+np.arange(320)[:,None]*16+np.array([4,10])).ravel()
obs=C[:,[4,10]].ravel()
obs=obs-obs.mean()
t=time.time(); top=[]
for seed in range(100000):
    r=np.random.RandomState(seed).randint(0,2**32,size=41296,dtype=np.uint32)
    pred=(r[idx]&0xffffff).astype(np.float64)/2**25-.25
    score=float(pred@obs/(np.linalg.norm(pred)*np.linalg.norm(obs)))
    if len(top)<10 or score>top[-1][0]:
        top.append((score,seed)); top=sorted(top,reverse=True)[:10]
    if score>.8:
        print("strong match",score,seed)
        np.save("/work/init_seed.npy",np.array(seed))
        break
print("top",top,"seconds",time.time()-t)
np.save("/work/seed_search_top.npy",np.array(top))
