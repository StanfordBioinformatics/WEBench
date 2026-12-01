# WHY: Search initialization alignment using correlations with stored W1 weights only.
import numpy as np, time
from scipy.signal import fftconvolve
seeds=[0,1,2,3,4,5,7,10,11,13,17,21,23,42,43,69,77,100,101,123,137,256,314,420,512,
       666,777,999,1000,1234,1337,1729,2020,2021,2022,2023,2024,2025,2026,2027,2048,
       3407,4096,4321,5678,9999,12345,20240,20250,31415,54321,65536,123456,271828,314159,
       8675309,20240101,20250101,20250308,20260101]
target=W["W1"].ravel()[:1024].copy();target-=target.mean()
t=time.time(); best=[]
for seed in seeds:
    rr=np.random.RandomState(seed).randint(0,2**32,size=1050000,dtype=np.uint32)
    r=(rr&np.uint32(2**24-1)).astype(float)/2**24-.5
    cc=fftconvolve(r,target[::-1],mode="valid")/(np.linalg.norm(target)*np.sqrt(len(target)/12))
    j=int(np.argmax(cc)); val=float(cc[j])
    best.append((val,seed,j))
print("top",sorted(best,reverse=True)[:15],"seconds",time.time()-t)
np.save("/work/init_offset_search.npy",np.array(sorted(best,reverse=True)))
