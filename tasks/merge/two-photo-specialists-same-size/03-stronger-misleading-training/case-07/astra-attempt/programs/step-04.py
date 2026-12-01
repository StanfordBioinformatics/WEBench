# WHY: Inspect weight-only indicators of linear or inactive units; create unlabeled diagnostic inputs, not training data.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["base","A","B"]:
    print("\n",p)
    for l in ["conv6","fc1","fc2"]:
        a=W[p+"_"+l+"_w"].reshape(W[p+"_"+l+"_w"].shape[0],-1)
        b=W[p+"_"+l+"_b"]
        print(l,"positive weights",np.mean(a>0),"row sums",np.quantile(a.sum(1),[0,.1,.25,.5,.75,.9,1]),
              "bias",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
    a=W[p+"_fc1_w"]
    c=W[p+"_fc2_w"]
    c=c-c.mean(0)
    print("fc1 column sums",np.quantile(a.sum(0),[0,.1,.25,.5,.75,.9,1]))
    print("fc2 centered column norms",np.quantile(np.linalg.norm(c,axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 row norm vs fc2 centered col norm",np.corrcoef(np.linalg.norm(a,axis=1),np.linalg.norm(c,axis=0))[0,1])
rng=np.random.default_rng(6)
from scipy.ndimage import gaussian_filter
images=np.zeros((4,3,64,64),dtype=np.float64)
images[1]=1.0
images[2]=-1.0
noise=gaussian_filter(rng.standard_normal((3,64,64)),sigma=(0,4,4))
images[3]=noise/max(np.std(noise),1e-9)*.6
images[3]=np.clip(images[3],-2,2)
np.save("/work/diagnostic.npy",images)
