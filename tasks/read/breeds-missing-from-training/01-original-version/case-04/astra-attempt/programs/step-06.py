# WHY: Compare the full first-layer weights against shifted random-initialization sequences, using FFT correlations of weights only.
import numpy as np, time
from scipy.fft import rfft, irfft
a=np.asarray(W["conv1_w"]).reshape(32,45)
a=a/np.linalg.norm(a,axis=1,keepdims=True)
v=a.ravel()
nfft=8192
nraw=6753
spec=np.conj(rfft(v,n=nfft))
start=time.time()
best=[]
matches=[]
for seed in range(100000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=nraw,dtype=np.uint32)
    u=(raw&np.uint32(0xffffff)).astype(np.float64)/2**23-1
    corr=irfft(rfft(u,n=nfft)*spec,n=nfft)[:nraw-len(v)+1]/(32*np.sqrt(15))
    off=int(np.argmax(corr))
    score=float(corr[off])
    if len(best)<10 or score>best[-1][0]:
        best.append((score,seed,off))
        best.sort(reverse=True)
        best=best[:10]
    if score>.35:
        matches.append((score,seed,off))
        break
print("Seconds:",time.time()-start,"last seed:",seed)
print("Top correlations:",best)
print("Strong matches:",matches)
np.savez("/work/init_scan_shifted.npz",best=np.asarray(best),matches=np.asarray(matches))
