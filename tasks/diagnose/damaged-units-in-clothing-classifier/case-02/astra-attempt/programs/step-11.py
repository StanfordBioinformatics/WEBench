# WHY: Search unknown initializer offsets by weight-tensor correlation; no network inputs or activations are computed.
import numpy as np,time
from scipy.signal import fftconvolve
z=np.load("/work/source.npz")
tar=np.r_[z["W2"].ravel()*np.sqrt(12),z["b2"]*np.sqrt(12)]
tar-=tar.mean();norm=np.linalg.norm(tar)
seeds=list(range(2048))+[3141,4096,8192,9999,10000,12345,54321,2024,2025,2026,1234,1337,4200,53000,60000,100000,123456,1234567]
best=[];t=time.time()
N=160000
for seed in seeds:
    raw=np.random.RandomState(seed).randint(0,2**32,size=N+len(tar),dtype=np.uint32)
    f=(raw&0xffffff).astype(np.float64)/2**24*2-1
    dot=fftconvolve(f,tar[::-1],mode="valid")
    off=int(np.argmax(dot))
    q=f[off:off+len(tar)];q-=q.mean()
    corr=float(dot[off]/(norm*np.linalg.norm(q)))
    if len(best)<12 or corr>best[-1][0]:
        best.append((corr,seed,off));best.sort(reverse=True);best=best[:12]
    if corr>.45:
        print("STRONG",corr,seed,off)
print("seconds",time.time()-t,"best",best)
np.savez("/work/offset_seed_scan.npz",results=np.array(best))
