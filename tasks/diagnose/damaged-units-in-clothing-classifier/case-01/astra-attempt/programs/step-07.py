# WHY: Search initialization fingerprints in supplied weight differences; no network behavior is evaluated.
import numpy as np, time
A=np.load("/work/source.npz")["W1"]
target=A[0,:3]-A[0,0]
hits=[]; best=[]; t=time.time()
# Search ordinary seeds with possible preceding RNG consumption.
for seed in range(3000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=80032,dtype=np.uint32)
    u=(raw&np.uint32(0xffffff)).astype(np.float64)/(2**24*14)
    e=np.maximum(abs(u[1:-27]-u[:-28]-target[1]),abs(u[2:-26]-u[:-28]-target[2]))
    qi=np.argmin(e)
    if e[qi]<2e-5:
        long=np.array([0,1,2,25,26,27,28])
        r=A[0,long]-u[qi+long]
        hits.append((float(e[qi]),seed,int(qi),float(np.std(r)),r-r[0]))
    if len(best)<15 or e[qi]<best[-1][0]:
        best.append((float(e[qi]),seed,int(qi)))
        best=sorted(best)[:15]
print("elapsed",time.time()-t)
print("nearest short fingerprints",best)
print("long fingerprints")
for h in sorted(hits,key=lambda x:x[3])[:15]: print(h)
np.savez("/work/offset_scan.npz", hits=np.array([[x[0],x[1],x[2],x[3]] for x in hits]))
