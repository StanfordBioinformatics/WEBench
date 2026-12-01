# WHY: Search a wider seed range using weight correlations, then independently verify strong hits against fc1 biases.
import numpy as np, time
from scipy.signal import correlate
C=np.asarray(W["conv1_w"]).reshape(32,-1)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
tgt=C.ravel(); tgt-=tgt.mean(); tgt/=np.linalg.norm(tgt)
bt=np.asarray(W["fc1_b"]);bt=bt-bt.mean();bt/=np.linalg.norm(bt)
best=[]; hits=[];t=time.time()
ranges=[(20000,1000000),(20230000,20270000)]
for start,stop in ranges:
    for seed in range(start,stop):
        r=np.random.RandomState(seed).randint(0,2**32,size=1696,dtype=np.uint32)
        f=(r&0xffffff).astype(np.float64)/2**24-.5
        for off in (0,128,256):
            z=f[off:off+1440]
            score=float(z@tgt/np.linalg.norm(z))
            if len(best)<20 or score>best[-1][0]:
                best.append((score,seed,off));best.sort(reverse=True);best=best[:20]
            if score>.20:
                lo=324256;hi=329376
                r2=np.random.RandomState(seed).randint(0,2**32,size=hi+128,dtype=np.uint32)
                f2=(r2[lo:hi+128]&0xffffff).astype(float)/2**24-.5
                cc=correlate(f2,bt,mode="valid",method="fft")
                p=int(np.argmax(cc))
                z2=f2[p:p+128];ccmax=float(cc[p]/np.linalg.norm(z2-z2.mean()))
                hits.append((score,seed,off,ccmax,lo+p))
    print("completed",start,stop,"elapsed",time.time()-t)
print("hits:",hits)
print("best:",best)
np.save("/work/seed_conv_1m.npy",np.array(best))
np.save("/work/seed_conv_hits.npy",np.array(hits))
