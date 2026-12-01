# WHY: Cross-correlate conv1 weights against longer initialization streams for common
# seeds, allowing prior random allocations. No inputs or activations are computed.
import numpy as np, time
from scipy.fft import rfft,irfft
a=W["conv1_w"].reshape(32,45).copy()
a/=np.linalg.norm(a,axis=1,keepdims=True)
a=a.ravel()
n=180
t=(a[:n]-a[:n].mean()).astype(np.float32)
N=2**20
tf=rfft(t[::-1],n=N)
den=np.linalg.norm(t)*np.sqrt(n/12)
seeds=list(range(256))+[512,777,977,1000,1001,1024,1234,1337,1729,1776,
                      2000,2023,2024,2025,2026,2048,3000,3141,4096,4242,5000,
                      10000,12345,20000,30000,31415,54321,65536,123456,314159,
                      1234567,8675309,13371337,20240101,20250101,20260101]
tops=[];hits=[];t0=time.time()
for seed in seeds:
    r=np.random.RandomState(seed).randint(0,2**32,N,dtype=np.uint32)
    z=(r&0xffffff).astype(np.float32)/2**24-.5
    corr=irfft(rfft(z)*tf,n=N)[n-1:]/den
    j=int(np.argmax(corr));s=float(corr[j])
    tops.append((s,seed,j))
    if s>.5:
        rr=np.random.RandomState(seed).randint(0,2**32,j+1440,dtype=np.uint32)
        zz=(rr[j:]&0xffffff).astype(float)/2**24-.5
        full=float(np.dot(a,zz)/(np.linalg.norm(a)*np.linalg.norm(zz)))
        hits.append((full,seed,j,s))
print("Top long-offset matches:",sorted(tops,reverse=True)[:15])
print("Full-tensor validation:",sorted(hits,reverse=True))
print("Seconds:",time.time()-t0)
np.savez("/work/long_offset_hits.npz",hits=np.array(hits))
