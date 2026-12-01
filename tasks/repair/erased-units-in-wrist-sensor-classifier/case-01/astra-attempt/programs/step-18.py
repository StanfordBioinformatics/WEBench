# WHY: Check initialization offsets against nearly inactive weight columns; inspect local compiler availability for weight arithmetic only.
import numpy as np, time
from scipy.signal import fftconvolve
try:
    import shutil
    print("local compilers",shutil.which("cc"),shutil.which("g++"))
except Exception as e:
    print("compiler availability check failed",type(e).__name__,str(e))
C=W["W3"];mask=np.zeros_like(C);mask[:,[2,4]]=C[:,[2,4]]
target=mask.ravel();target[target!=0]-=C[:,[2,4]].mean()
scale=np.linalg.norm(target)*np.sqrt(640/12)
seeds=list(range(128))+[137,256,314,420,512,666,777,999,1000,1234,1337,1729,2020,2021,2022,2023,
       2024,2025,2026,2027,2048,3407,4096,4321,5678,9999,12345,31415,54321,
       123456,271828,314159,8675309,20240101,20250101,20250308,20260101]
best=[];t=time.time()
for seed in seeds:
    rr=np.random.RandomState(seed).randint(0,2**32,size=1100000,dtype=np.uint32)
    r=(rr&np.uint32(2**24-1)).astype(float)/2**24-.5
    cc=fftconvolve(r,target[::-1],mode="valid")/scale
    j=int(np.argmax(cc));best.append((float(cc[j]),seed,j))
print("best",sorted(best,reverse=True)[:10],"seconds",time.time()-t)
