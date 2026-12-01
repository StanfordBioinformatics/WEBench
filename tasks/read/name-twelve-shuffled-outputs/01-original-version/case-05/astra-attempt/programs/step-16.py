# WHY: Recover possible initialization order through weight-only random-number fingerprints, with independent verification.
import numpy as np,time
from scipy.signal import correlate
exec(open("/work/mt_early.py").read())
C=np.asarray(W["conv1_w"]).reshape(32,-1)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
full=C.ravel().copy();full-=full.mean();full/=np.linalg.norm(full)
tgt=full[:64].copy();tgt-=tgt.mean();tgt/=np.linalg.norm(tgt)
bt=np.asarray(W["fc1_b"]);bt=bt-bt.mean();bt/=np.linalg.norm(bt)
t=time.time();hits=[];nc=0;best=(-1,None)
stop_search=False
for start in range(0,700000000,65536):
    seeds=np.arange(start,min(start+65536,700000000),dtype=np.uint32)
    sc=early_score(seeds,tgt)
    for j in np.flatnonzero(sc>.40):
        seed=int(seeds[j]);nc+=1
        rr=np.random.RandomState(seed).randint(0,2**32,1440,dtype=np.uint32)
        f=(rr&0xffffff).astype(float)/2**24-.5
        score=float(f@full/np.linalg.norm(f))
        if score>best[0]:best=(score,seed)
        if score>.22:
            rr=np.random.RandomState(seed).randint(0,2**32,500000,dtype=np.uint32)
            f=(rr&0xffffff).astype(float)/2**24-.5
            cc=correlate(f,bt,mode="valid",method="fft")
            p=int(np.argmax(cc));z=f[p:p+128]
            bc=float(cc[p]/np.linalg.norm(z-z.mean()))
            hits.append((score,seed,bc,p))
            if bc>.75:stop_search=True
    if stop_search:break
print("last seed",int(seeds[-1]),"seconds",time.time()-t,"screened",nc,"best",best,"hits",hits)
np.save("/work/seed_700m_hits.npy",np.array(hits))
np.save("/work/seed_progress.npy",np.array([int(seeds[-1])+1]))
