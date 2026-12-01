# WHY: Compare supplied conv1 weight directions with standard initialization draws; no inputs or activations are computed.
import numpy as np, time
from scipy.signal import correlate
C=np.asarray(W["conv1_w"]).reshape(32,-1)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
tgt=C.ravel(); tgt=tgt-tgt.mean(); tgt/=np.linalg.norm(tgt)
best=[]; t=time.time()
offsets=[0,128,256,32,64]
for seed in range(20000):
    r=np.random.RandomState(seed).randint(0,2**32,size=1440+256,dtype=np.uint32)
    f=(r&0xffffff).astype(np.float64)/2**24-.5
    for off in offsets:
        z=f[off:off+1440]
        score=float(z@tgt/np.linalg.norm(z))
        if len(best)<20 or score>best[-1][0]:
            best.append((score,seed,off));best.sort(reverse=True);best=best[:20]
print("seconds",time.time()-t)
print("best",best)
np.save("/work/seed_conv_20k.npy",np.array(best))
