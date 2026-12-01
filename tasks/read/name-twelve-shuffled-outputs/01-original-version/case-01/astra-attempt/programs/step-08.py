# WHY: Extend a weights-only initialization-fingerprint search to seeds 10000–199999 at plausible constructor offsets.
import numpy as np, time
v=W["conv2_w"].ravel()[:1024].copy()
v-=v.mean(); v/=np.linalg.norm(v)*np.sqrt(len(v))
offsets=np.array([1440,1472,1568,1600,1696,1728,2880,2912,2944,3008,3040,3072])
ix=offsets[:,None]+np.arange(1024)[None,:]
best=[]
t=time.time()
for seed in range(10000,200000):
    r=np.random.RandomState(seed).randint(0,2**32,size=4096,dtype=np.uint32)
    z=((r & np.uint32(0xffffff)).astype(float)/2**24-.5)*np.sqrt(12)
    c=np.einsum("ij,j->i",z[ix],v)
    j=int(np.argmax(np.abs(c)))
    if abs(c[j])>.16:
        best.append((float(abs(c[j])),seed,int(offsets[j]),float(c[j])))
print("elapsed",time.time()-t)
print("hits",sorted(best,reverse=True)[:30])
np.save("/work/seed_scan_200k.npy",np.asarray(best))
