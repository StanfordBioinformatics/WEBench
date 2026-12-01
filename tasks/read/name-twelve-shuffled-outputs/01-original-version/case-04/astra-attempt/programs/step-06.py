# WHY: Test unknown initialization offsets by correlating PRNG streams with a sparse fc1 weight template.
import numpy as np, time, heapq
from scipy.fft import rfft, irfft, next_fast_len

f=np.asarray(W["fc1_w"])
rows=np.array([14,46,55,57,61,62,63,65,80,102,104,108,120])
template=np.zeros_like(f)
template[rows]=f[rows]-f[rows].mean(axis=1,keepdims=True)
t=template.ravel()
L=700000
nfft=next_fast_len(L+len(t)-1)
tf=rfft(t[::-1],nfft)
norm=np.linalg.norm(t)*np.sqrt(len(rows)*128/12)
special=[12345,123456,1234567,12345678,123456789,20240101,20250101,
         20250301,20250401,20250501,20250601,20250701,20250801,20250901,
         20251001,20251101,20251201,8675309,3141592,31415926,2718281,
         0xdeadbeef,0xc0ffee,0x12345678,2147483647,4294967295]
best=[]; start=time.time()
for seed in list(range(2000))+special:
    raw=np.random.RandomState(seed).randint(0,2**32,size=L,dtype=np.uint32)
    x=(raw&0xffffff).astype(np.float64)/16777216.0-0.5
    corr=irfft(rfft(x,nfft)*tf,nfft)[len(t)-1:L]/norm
    k=int(np.argmax(corr)); item=(float(corr[k]),int(seed),k)
    if len(best)<20: heapq.heappush(best,item)
    elif item[0]>best[0][0]: heapq.heapreplace(best,item)
    if item[0]>0.4:
        print("Strong initialization fingerprint:",item)
        break
print("Best arbitrary-offset matches:",sorted(best,reverse=True))
print("seconds:",time.time()-start)
np.save("/work/offset_seed_scan.npy",np.array(sorted(best,reverse=True)))
