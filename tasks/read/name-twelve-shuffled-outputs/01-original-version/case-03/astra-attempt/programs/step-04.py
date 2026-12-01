# WHY: Inspect weight distributions and compare them with an alternative initialization
# mechanism. All comparisons are between weight tensors and PRNG-generated weights.
import numpy as np, time
from scipy.stats import kurtosis
a = W["fc1_w"]
stats = [(i, np.linalg.norm(a[i]),np.max(np.abs(a[i])),
          kurtosis(a[i],fisher=True),W["fc1_b"][i],np.linalg.norm(W["fc2_w"][:,i]))
         for i in range(128)]
print("fc1 rows: index,norm,maxabs,kurtosis,bias,outgoing_norm")
for v in sorted(stats,key=lambda v:v[2])[:35]: print(v)
print("fc1 col/row norm ranges:", np.quantile(np.linalg.norm(a,axis=0),[0,.25,.5,.75,1]),
      np.quantile(np.linalg.norm(a,axis=1),[0,.25,.5,.75,1]))
for k in ["conv1_w","conv2_w","conv3_w","conv4_w","conv5_w","conv6_w"]:
    b=W[k].reshape(W[k].shape[0],-1)
    print(k,"row norm quantiles",np.quantile(np.linalg.norm(b,axis=1),[0,.25,.5,.75,1]),
          "row kurtosis",np.quantile(kurtosis(b,axis=1),[0,.25,.5,.75,1]))

a=W["conv1_w"].reshape(32,45).copy()
a/=np.linalg.norm(a,axis=1,keepdims=True)
a=a.ravel()
best=[]
t0=time.time()
for seed in range(20000):
    r=np.random.RandomState(seed).randint(0,2**32,size=1440,dtype=np.uint32)
    u=(r&0xffffff).astype(float).reshape(-1,16)/2**24
    rad=np.sqrt(-2*np.log1p(-u[:,:8]))
    ang=2*np.pi*u[:,8:]
    z=np.concatenate([rad*np.cos(ang),rad*np.sin(ang)],axis=1).ravel()
    s=np.dot(a,z)/(np.linalg.norm(a)*np.linalg.norm(z))
    best.append((abs(s),seed,s))
print("Normal-initialization top:",sorted(best,reverse=True)[:15])
print("Seconds",time.time()-t0)
