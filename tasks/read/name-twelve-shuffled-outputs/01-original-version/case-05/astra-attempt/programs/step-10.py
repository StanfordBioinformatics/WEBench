# WHY: Search initialization fingerprints efficiently; all scores compare random initialization arrays with supplied weights.
import numpy as np,time
from scipy.signal import correlate
exec(open("/work/mt_batch.py").read())
C=np.asarray(W["conv1_w"]).reshape(32,-1)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
full=C.ravel().copy();full-=full.mean();full/=np.linalg.norm(full)
short=full[:180].copy();short-=short.mean();short/=np.linalg.norm(short)
bt=np.asarray(W["fc1_b"]);bt=bt-bt.mean();bt/=np.linalg.norm(bt)
best=[];hits=[];screened=0;t=time.time()
stop_search=False
for start in range(1000000,50000000,8192):
    seeds=np.arange(start,min(start+8192,50000000),dtype=np.uint32)
    rr=first_draws(seeds,436)
    ff=(rr&0xffffff).astype(np.float32)/np.float32(2**24)-np.float32(.5)
    cand=set()
    for off in (0,128,256):
        z=ff[off:off+180]
        sc=short@z/np.sqrt(np.sum(z*z,axis=0))
        for j in np.flatnonzero(sc>.28):
            cand.add((int(seeds[j]),off))
    screened+=len(cand)
    for seed,off in cand:
        r=np.random.RandomState(seed).randint(0,2**32,size=1696,dtype=np.uint32)
        f=(r&0xffffff).astype(float)/2**24-.5
        z=f[off:off+1440]
        score=float(z@full/np.linalg.norm(z))
        if len(best)<20 or score>best[-1][0]:
            best.append((score,seed,off));best.sort(reverse=True);best=best[:20]
        if score>.22:
            r2=np.random.RandomState(seed).randint(0,2**32,size=400000,dtype=np.uint32)
            f2=(r2&0xffffff).astype(float)/2**24-.5
            cc=correlate(f2,bt,mode="valid",method="fft")
            p=int(np.argmax(cc)); z2=f2[p:p+128]
            bc=float(cc[p]/np.linalg.norm(z2-z2.mean()))
            hits.append((score,seed,off,bc,p))
            if bc>.75: stop_search=True
    if stop_search: break
print("last seed",int(seeds[-1]),"elapsed",time.time()-t,"screened",screened)
print("hits",hits)
print("best",best)
np.save("/work/seed_wide_hits.npy",np.array(hits))
np.save("/work/seed_wide_best.npy",np.array(best))
