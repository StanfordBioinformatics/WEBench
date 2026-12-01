# WHY: Compare first-layer weights against explicitly generated MT19937 uniform initializations.
import numpy as np, time
A=np.asarray(W["conv1_w"]).reshape(32,45)
T=(A/np.linalg.norm(A,axis=1,keepdims=True)).ravel()
tn=np.linalg.norm(T)
print("conv1 row norms",np.round(np.linalg.norm(A,axis=1),3))
print("head column ranges",np.round(np.max(np.abs(W["fc2_w"]),axis=0),3))
start=time.time()
best=[]
for seed in range(100000):
    r=np.random.RandomState(seed).randint(0,2**32,size=1440,dtype=np.uint32)
    v=(r & np.uint32(0xffffff)).astype(np.float64)/8388608.-1.
    corr=float(v@T/(np.linalg.norm(v)*tn))
    if len(best)<30 or corr>best[-1][0]:
        best.append((corr,seed));best.sort(reverse=True);best=best[:30]
print("top first-layer init correlations",best)
print("seconds",time.time()-start)
np.save("/work/seed_candidates.npy",np.array(best))
