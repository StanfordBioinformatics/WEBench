# WHY: Search remaining moderate-sized initialization seeds using intact second-layer weights only.
import numpy as np,time
z=np.load("/work/source.npz")
tar=np.r_[z["W2"].ravel()*np.sqrt(12),z["b2"]*np.sqrt(12)]
tar-=tar.mean();tn=np.linalg.norm(tar)
best=[];found=[];t=time.time()
for seed in range(50000,2000000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=10252,dtype=np.uint32)
    q=(raw[9420:]&0xffffff).astype(np.float64)/2**24*2-1
    q-=q.mean()
    corr=float(q@tar/(tn*np.linalg.norm(q)))
    if len(best)<6 or corr>best[-1][0]:
        best.append((corr,seed));best.sort(reverse=True);best=best[:6]
    if corr>.45:
        found.append((corr,seed));break
print("seconds",time.time()-t,"best",best,"strong",found)
np.savez("/work/final_seed_scan.npz",results=np.array(best))
if found:
    seed=found[0][1]
    raw=np.random.RandomState(seed).randint(0,2**32,size=10902,dtype=np.uint32)
    f=(raw&0xffffff).astype(np.float64)/2**24*2-1
    np.savez("/work/initial.npz",
        W1=f[:9408].reshape(12,784)/28,b1=f[9408:9420]/28,
        W2=f[9420:10188].reshape(64,12)/np.sqrt(12),b2=f[10188:10252]/np.sqrt(12),
        W3=f[10252:10892].reshape(10,64)/8,b3=f[10892:]/8,
        seed=np.array(seed))
