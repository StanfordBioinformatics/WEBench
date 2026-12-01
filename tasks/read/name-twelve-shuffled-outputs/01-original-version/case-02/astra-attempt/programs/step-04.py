# WHY: Examine possible initialization remnants and test alignment of candidate random sequences with fc1 weights.
import numpy as np
from scipy.signal import correlate
from scipy.fft import dctn
A=np.asarray(W["fc1_w"])
B=np.asarray(W["fc2_w"])
for i in range(128):
    if np.max(np.abs(B[:,i])) < .091:
        print("column",i,"fc1 min/max/mean/std",*[round(float(x),6) for x in (A[i].min(),A[i].max(),A[i].mean(),A[i].std())],"bias",W["fc1_b"][i],"head max",np.abs(B[:,i]).max())
C=dctn(W["conv1_w"],axes=(1,2,3),norm="ortho")
print("conv1 DCT energy by RGB frequency",np.sum(C*C,axis=(0,2,3)))
print("conv1 DCT spatial energy\n",np.sum(C*C,axis=(0,1)))
seeds=set(np.load("/work/seed_candidates.npy")[:,1].astype(int))
seeds.update([0,1,2,3,4,5,7,9,10,11,12,13,17,21,23,42,43,100,123,1337,2024,2025,2026,1729,13370,31415,271828,314159,8675309,123456,1234567,100000,100001,1000003,100003,999,9999,1234,12345,123456789])
T=A.ravel()
T=T/np.linalg.norm(T)
best=[]
for seed in sorted(seeds):
    r=np.random.RandomState(seed).randint(0,2**32,size=340000,dtype=np.uint32)
    v=(r & np.uint32(0xffffff)).astype(float)/8388608.-1.
    c=correlate(v[300000:340000],T,mode="valid",method="fft")/np.sqrt(T.size/3)
    q=np.argmax(c)
    best.append((float(c[q]),seed,int(q+300000)))
print("best fc1 alignment",sorted(best,reverse=True)[:20])
