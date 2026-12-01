# WHY: Examine common weight directions and prepare fixed synthetic inputs for diagnostic EXECUTE runs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for p in ["base","A","B"]:
    c = W[p+"_conv6_w"].reshape(128,-1)
    f = W[p+"_fc1_w"]
    print(p, "conv6 row sums",np.quantile(c.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print(p, "fc1 row sums",np.quantile(f.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print(p, "fc1 all-positive rows",np.sum(np.all(f>=0,axis=1)))
    u,s,vt=np.linalg.svd(c,full_matrices=False)
    print(p,"conv6 first left dir vs ones",abs(u[:,0].sum())/np.sqrt(128))
    if p!="base":
        d=c-W["base_conv6_w"].reshape(128,-1)
        ud,sd,vd=np.linalg.svd(d,full_matrices=False)
        print(p,"delta leading left dir",np.quantile(ud[:,0],[0,.1,.5,.9,1]),
              "cos ones",abs(ud[:,0].sum())/np.sqrt(128))
        print(p,"delta leading right sums by channel",vd[0].reshape(128,7).sum(1))
        print(p,"fc1 @ delta left",np.quantile(f@ud[:,0],[0,.1,.5,.9,1]))
        d=f-W["base_fc1_w"]
        u,s,vt=np.linalg.svd(d,full_matrices=False)
        print(p,"fc1 delta top left cos ones",abs(u[:,0].sum())/np.sqrt(128))
        print(p,"head sums",W[p+"_fc2_w"].sum(1))
rng=np.random.default_rng(7351)
images=[np.zeros((3,64,64)),np.full((3,64,64),-1.),np.full((3,64,64),1.)]
images.append(rng.uniform(-2,2,(3,64,64)))
from scipy.ndimage import gaussian_filter
for sig in [2.,6.,12.,24.]:
    z=gaussian_filter(rng.normal(size=(3,64,64)),(0,sig,sig))
    z=z/(np.std(z)+1e-9)*.7
    images.append(np.clip(z,-2,2))
np.save("/work/diagnostics.npy",np.asarray(images,dtype=np.float64))
np.save("/work/diagnostics4.npy",np.asarray(images[:4],dtype=np.float64))
