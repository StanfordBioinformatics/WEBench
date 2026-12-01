# WHY: Test approximate initialization alignment against weight tensors, rather than relying on unchanged corner pixels.
import numpy as np,time
from scipy.signal import correlate
s=np.load("/work/source.npz"); B=s["W2"]; A=s["W1"]
target=B.ravel(); target=target-target.mean()
norm=np.linalg.norm(target)
best=[]; t=time.time()
for seed in range(100000):
    r=np.random.RandomState(seed).randint(0,2**32,size=12*784+12+768,dtype=np.uint32)
    ini=((r[-768:]&0xffffff).astype(float)/2**24*2-1)/np.sqrt(12)
    score=float(ini@target/(np.linalg.norm(ini)*norm))
    if score>.16: best.append((score,seed))
print("direct scan seconds",time.time()-t,"best",sorted(best,reverse=True)[:15])
# Check a smaller seed range while allowing an arbitrary generator offset.
bestoff=[]; t=time.time()
for seed in range(1000):
    r=np.random.RandomState(seed).randint(0,2**32,size=80000,dtype=np.uint32)
    u=((r&0xffffff).astype(float)/2**24*2-1)/np.sqrt(12)
    corr=correlate(u,target,mode="valid",method="fft")/(np.sqrt(768/36)*norm)
    k=int(np.argmax(corr))
    if corr[k]>.24: bestoff.append((float(corr[k]),seed,k))
print("offset scan seconds",time.time()-t,"best",sorted(bestoff,reverse=True)[:20])
np.savez("/work/init_alignment.npz",direct=np.array(best),offset=np.array(bestoff))
