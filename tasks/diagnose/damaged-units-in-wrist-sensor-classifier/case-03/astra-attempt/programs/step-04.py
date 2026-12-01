# WHY: Search for a random-initialization fingerprint using only weight tensors.
import numpy as np, time
D=np.load("/work/source.npz")
C=D["W3"]
inds=np.argsort(np.linalg.norm(C,axis=1))[:16]
print("Small W3 rows",inds)
print("Fraction outside init bounds",np.mean(np.abs(C[inds])>.0625,axis=1))
offset=12*96+12+256*12+256
# PyTorch CPU uniform float draws use the low 24 bits of MT19937 outputs.
coords=np.concatenate([offset+int(i)*256+np.arange(256) for i in inds])
target=C[inds].ravel()
n=int(coords.max()+1)
best=[]
t=time.time()
for seed in range(10000):
    r=np.random.RandomState(seed).randint(0,2**32,size=n,dtype=np.uint32)
    z=(r[coords]&np.uint32(0xffffff)).astype(np.float64)/2**24*.125-.0625
    score=float(z@target/np.linalg.norm(z)/np.linalg.norm(target))
    if len(best)<12 or score>best[-1][0]:
        best.append((score,seed,float(np.mean(np.abs(z-target)<1e-7))))
        best=sorted(best,reverse=True)[:12]
print("Best matches",best,"seconds",time.time()-t)
np.save("/work/seed_search.npy",np.array(best))
