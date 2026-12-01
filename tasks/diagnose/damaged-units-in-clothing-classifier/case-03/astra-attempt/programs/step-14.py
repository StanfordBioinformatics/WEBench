# WHY: Check whether generator advancement explains the failed initialization search, using approximate W2 weight alignment only.
import numpy as np,time
from scipy.signal import correlate
s=np.load("/work/source.npz"); target=s["W2"].ravel()
target=target-target.mean()
den=np.sqrt(768/36)*np.linalg.norm(target)
t=time.time(); best=[]; found=[]
for seed in range(1000,100000):
    r=np.random.RandomState(seed).randint(0,2**32,size=80000,dtype=np.uint32)
    u=((r&0xffffff).astype(float)/2**24*2-1)/np.sqrt(12)
    corr=correlate(u,target,mode="valid",method="fft")/den
    k=int(np.argmax(corr)); score=float(corr[k])
    if score>.23: best.append((score,seed,k))
    if score>.4:
        found.append((score,seed,k))
        print("strong candidate",found[-1],flush=True)
        break
print("elapsed",time.time()-t,"best",sorted(best,reverse=True)[:15])
np.savez("/work/init_offset_extended.npz",best=np.array(best),found=np.array(found))
