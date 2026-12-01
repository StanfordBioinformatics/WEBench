# WHY: Create diagnostic inputs (without evaluating a network) and inspect
# weight-only signatures of possible activation suppression.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(8021)
imgs=np.zeros((4,3,64,64),dtype=np.float64)
imgs[1]=rng.uniform(-2,2,(3,64,64))
z=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,5,5))
imgs[2]=np.clip(z/(np.std(z)+1e-12)*.8,-2,2)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
imgs[3,0]=1.2*xx
imgs[3,1]=1.2*yy
imgs[3,2]=np.cos(6*xx)*np.cos(6*yy)
np.save("/work/probes.npy",imgs)
for p in ("A","B"):
    c=W[p+"_conv6_w"].reshape(128,-1)
    dc=c-W["base_conv6_w"].reshape(128,-1)
    f=W[p+"_fc1_w"]
    print(p,"conv6 row delta norms",np.quantile(np.linalg.norm(dc,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print(p,"conv6 delta row sums",np.quantile(dc.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print(p,"fc1 delta row norms",np.quantile(np.linalg.norm(f-W["base_fc1_w"],axis=1),[0,.1,.25,.5,.75,.9,1]))
    print(p,"conv6 row sums sorted",np.round(np.sort(c.sum(axis=1)),2))
