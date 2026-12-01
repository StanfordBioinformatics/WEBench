# WHY: Match a nearly unchanged weight row against possible initialization streams, allowing unknown draw offsets.
import numpy as np, time
from scipy.signal import correlate
D=np.load("/work/source.npz")
target=D["W3"][13].copy()
target-=target.mean()
seeds=list(range(1000))+[1000,1001,1024,1234,1337,1729,2020,2021,2022,2023,2024,2025,2026,3141,4321,5678,9999,10000,12345,31415,54321,65536,99999,100000,104729,123456,1234567,202401,202501,20240101,20250101,20250301,20260101]
best=[]
t=time.time()
for seed in seeds:
    r=np.random.RandomState(seed).randint(0,2**32,size=110000,dtype=np.uint32)
    z=(r&np.uint32(0xffffff)).astype(np.float64)/2**24-.5
    cc=correlate(z,target,mode="valid",method="fft")/(np.linalg.norm(target)*np.sqrt(256/12))
    k=int(cc.argmax()); s=float(cc[k])
    if len(best)<8 or s>best[-1][0]:
        best=sorted(best+[(s,seed,k,k-13*256)],reverse=True)[:8]
print("Best offset matches",best,"seconds",time.time()-t)
np.save("/work/seed_offsets.npy",np.array(best))
