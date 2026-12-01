# WHY: Search for residual correlation with candidate random initializations, using only supplied weights.
import numpy as np, time, importlib.util
from scipy.stats import kurtosis
A=np.asarray(W["conv1_w"]).reshape(32,45)
T=A/np.linalg.norm(A,axis=1,keepdims=True)
T=T.ravel()
print("torch available",importlib.util.find_spec("torch") is not None)
print("conv1 row norms",np.round(np.linalg.norm(A,axis=1),3))
B=np.asarray(W["fc2_w"])
print("head column ranges",np.round(np.max(np.abs(B),axis=0),3))
start=time.time()
best=[]
for seed in range(100000):
    r=np.random.RandomState(seed).randint(0,2**32,size=1440,dtype=np.uint32)
    v=(r & np.uint32(0xffffff)).astype(np.float64)/8388608.-1.
    corr=float(v@T/(np.linalg.norm(v)*np.linalg.norm(T)))
    if len(best)<30 or corr>best[-1][0]:
        best.append((corr,seed));best.sort(reverse=True);best=best[:30]
print("top first-layer init correlations",best)
print("seconds",time.time()-start)
np.save("/work/seed_candidates.npy",np.array(best))
