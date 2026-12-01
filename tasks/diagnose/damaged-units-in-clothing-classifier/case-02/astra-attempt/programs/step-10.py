# WHY: Identify the training initialization by correlating supplied second-layer weights with generated initial weight tensors.
import numpy as np,time
z=np.load("/work/source.npz");v=z["W2"];w=z["W3"]
target=np.r_[v.ravel()*np.sqrt(12), z["b2"]*np.sqrt(12)]
target-=target.mean()
best=[];t=time.time()
for seed in range(50000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=10902,dtype=np.uint32)
    f=(raw&0xffffff).astype(np.float64)/2**24*2-1
    q=f[9420:10252];q=q-q.mean()
    corr=q@target/(np.linalg.norm(q)*np.linalg.norm(target))
    if len(best)<12 or corr>best[-1][0]:
        best.append((corr,seed));best.sort(reverse=True);best=best[:12]
print("seconds",time.time()-t,"best W2 initialization correlations",best)
for corr,seed in best[:5]:
    raw=np.random.RandomState(seed).randint(0,2**32,size=10902,dtype=np.uint32)
    f=(raw&0xffffff).astype(np.float64)/2**24*2-1
    ini={"W1":f[:9408].reshape(12,784)/28, "b1":f[9408:9420]/28,
         "W2":f[9420:10188].reshape(64,12)/np.sqrt(12), "b2":f[10188:10252]/np.sqrt(12),
         "W3":f[10252:10892].reshape(10,64)/8, "b3":f[10892:]/8}
    print("seed",seed,"tensor correlations",[(k,float(np.corrcoef(ini[k].ravel(),z[k].ravel())[0,1])) for k in ini])
    print("incoming row correlations",[round(float(np.corrcoef(ini["W1"][j],z["W1"][j])[0,1]),4) for j in range(12)])
np.savez("/work/w2_seed_scan.npz",seeds=[p[1] for p in best],corrs=[p[0] for p in best])
