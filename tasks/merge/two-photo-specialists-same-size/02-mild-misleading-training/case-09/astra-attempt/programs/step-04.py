# WHY: Inspect weight sign structure and create fixed diagnostic inputs for EXECUTE.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["base","A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    f=W[p+"_fc1_w"]
    print("\n",p)
    for name,a in [("conv6",c),("fc1",f)]:
        print(name,"row sums",np.quantile(a.sum(1),[0,.1,.25,.5,.75,.9,1]))
        print(name,"positive fractions",np.quantile((a>0).mean(1),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 row sums full",f.sum(1))
rng=np.random.default_rng(811)
images=np.zeros((5,3,64,64),dtype=np.float64)
images[1]=-2
images[2]=2
images[3]=rng.uniform(-2,2,(3,64,64))
smooth=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,5,5))
images[4]=np.clip(smooth/smooth.std(),-2,2)
np.save("/work/probes.npy",images)
