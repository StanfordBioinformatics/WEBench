# WHY: Prepare diagnostic inputs and inspect cross-layer weight directions; no network is run here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(801)
ims=[np.zeros((3,64,64)),rng.uniform(-2,2,(3,64,64))]
for sigma in [1.5,4,10]:
    z=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sigma,sigma),mode="reflect")
    z=z/np.std(z)*0.7
    ims.append(np.clip(z,-2,2))
np.save("/work/probes.npy",np.array(ims,dtype=np.float64))
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for p in ["A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    f=W[p+"_fc1_w"]; o=W[p+"_fc2_w"]
    u,s,v=np.linalg.svd(c-W["base_conv6_w"].reshape(128,-1),full_matrices=False)
    print(p,"top delta direction:")
    print(" u top indices",np.argsort(np.abs(u[:,0]))[-24:])
    print(" v quantiles",np.quantile(v[0],[0,.1,.5,.9,1]))
    print(" fc1 times left sv norm",np.linalg.norm(f@u[:,:8],axis=0))
    print(" fc1 column norm quantiles",np.quantile(np.linalg.norm(f,axis=0),[0,.1,.5,.9,1]))
    print(" fc1 mean columns for high conv means",[(int(i),round(c.mean(1)[i],4),round(f[:,i].mean(),4),round(np.linalg.norm(f[:,i]),4)) for i in np.argsort(c.mean(1))[-16:]])
    print(" fc1 row sum quantiles",np.quantile(f.sum(1),[0,.1,.25,.5,.75,.9,1]))
