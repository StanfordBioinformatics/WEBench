# WHY: Calculate plausible initialization offsets and test standard small seeds against weight fingerprints.
import numpy as np, time
from scipy.signal import correlate
D={k:np.asarray(v) for k,v in W.items()}
nw=sum(D[f"conv{i}_w"].size for i in range(1,7))
nb=sum(D[f"conv{i}_b"].size for i in range(1,7))
print("conv weights",nw,"conv output channels",nb,
      "fc1 bias base",nw+16384)
base=nw+16384
lo=base-1024; hi=base+4096
target=D["fc1_b"]-D["fc1_b"].mean()
target/=np.linalg.norm(target)
seeds=list(range(256))+[3407,1234,2023,2024,2025,2026,1337,12345,54321,31415,314159,271828,8675309]
res=[]
t=time.time()
for seed in seeds:
    r=np.random.RandomState(seed).randint(0,2**32,size=hi+128,dtype=np.uint32)
    f=(r[lo:hi+128]&0xffffff).astype(np.float64)/2**24-.5
    c=correlate(f,target,mode="valid",method="fft")
    ss=np.convolve(f*f,np.ones(128),"valid")-np.convolve(f,np.ones(128),"valid")**2/128
    c/=np.sqrt(np.maximum(ss,1e-12))
    p=np.argmax(c)
    res.append((float(c[p]),int(seed),int(lo+p)))
print("seconds",time.time()-t)
print("best candidates:",sorted(res,reverse=True)[:20])
np.save("/work/seed_scan_initial.npy",np.array(res))
