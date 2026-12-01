# WHY: Compare conv2 weights against initialization draws for both plausible
# constructor offsets; deeper filters may retain more initialization information.
import numpy as np, time
w = W["conv2_w"].reshape(64,480)
t = w[:4].copy()
t /= np.linalg.norm(t,axis=1,keepdims=True)
t = t.ravel()
t /= np.linalg.norm(t)
best=[]
start=time.time()
for seed in range(65536):
    r = np.random.RandomState(seed).randint(0,2**32,size=1440+32+1920,dtype=np.uint32)
    u = (r & 0xffffff).astype(np.float64)*(1.0/2**24)-0.5
    for offset in (1440,1472):
        v=u[offset:offset+1920]
        score=float(v@t/np.linalg.norm(v))
        if len(best)<12 or score>best[-1][0]:
            best.append((score,seed,offset))
            best.sort(reverse=True)
            best=best[:12]
print("Best conv2 correlations:",best)
print("Seconds:",time.time()-start)
np.savez("/work/init_scan2.npz",best=np.array(best))
