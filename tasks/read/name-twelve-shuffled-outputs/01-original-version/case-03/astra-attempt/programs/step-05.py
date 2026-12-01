# WHY: Search PRNG stream offsets by cross-correlating initialization candidates with
# a fixed conv1 weight template. This is weight-only alignment, not network execution.
import numpy as np, time
a=W["conv1_w"].reshape(32,45).copy()
a/=np.linalg.norm(a,axis=1,keepdims=True)
a=a.ravel()
n=360
t=a[:n]
t=t-t.mean()
fft_n=2048
tf=np.fft.rfft(t[::-1],n=fft_n)
den=np.linalg.norm(t)/np.sqrt(12)*np.sqrt(n)
best=[]
hits=[]
t0=time.time()
for seed in range(20000):
    r=np.random.RandomState(seed).randint(0,2**32,size=fft_n,dtype=np.uint32)
    z=(r&0xffffff).astype(float)/2**24-.5
    corr=np.fft.irfft(np.fft.rfft(z)*tf,n=fft_n)[n-1:1024+n-1]/den
    j=int(np.argmax(corr)); s=float(corr[j])
    if s>.35:
        rs=np.random.RandomState(seed)
        r=rs.randint(0,2**32,size=j+1440,dtype=np.uint32)
        zz=(r[j:]&0xffffff).astype(float)/2**24-.5
        full=float(np.dot(a,zz)/(np.linalg.norm(a)*np.linalg.norm(zz)))
        hits.append((full,seed,j,s))
    if len(best)<20 or s>best[-1][0]:
        best=sorted(best+[(s,seed,j)],reverse=True)[:20]
print("Top prefix alignments:",best)
print("Validated hits:",sorted(hits,reverse=True)[:30])
print("Seconds:",time.time()-t0)
np.savez("/work/offset_scan.npz", best=np.array(best), hits=np.array(hits))
