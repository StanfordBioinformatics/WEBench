# WHY: Search initialization seeds by correlation with supplied fc1 biases, not network behavior.
import numpy as np, time
from scipy.signal import correlate
nw=sum(np.asarray(W[f"conv{i}_w"]).size for i in range(1,7))
lo=nw+16384-1024; hi=nw+16384+4096
tgt=np.asarray(W["fc1_b"]); tgt=tgt-tgt.mean(); tgt/=np.linalg.norm(tgt)
best=[]; hits=[]; t=time.time()
for seed in range(256,20000):
    r=np.random.RandomState(seed).randint(0,2**32,size=hi+128,dtype=np.uint32)
    f=(r[lo:hi+128]&0xffffff).astype(np.float64)/2**24-.5
    c=correlate(f,tgt,mode="valid",method="fft")
    cs=np.r_[0.,np.cumsum(f)]; cq=np.r_[0.,np.cumsum(f*f)]
    ss=cq[128:]-cq[:-128]-(cs[128:]-cs[:-128])**2/128
    c/=np.sqrt(np.maximum(ss,1e-12))
    p=np.argmax(c); score=float(c[p])
    if score>.6:
        hits.append((score,seed,int(lo+p)))
    if len(best)<20 or score>best[-1][0]:
        best.append((score,seed,int(lo+p)));best.sort(reverse=True);best=best[:20]
print("seconds",time.time()-t,"hits",hits)
print("best",best)
np.save("/work/seed_scan_20k.npy",np.array(best))
