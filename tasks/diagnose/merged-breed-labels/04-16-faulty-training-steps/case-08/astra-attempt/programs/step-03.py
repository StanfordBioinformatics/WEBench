# WHY: Build fixed color and texture probes for permitted EXECUTE diagnostics, without running the network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(721)
images=[]; names=[]
for c in [-1.8,-0.9,0.,0.9,1.8]:
    images.append(np.full((3,64,64),c)); names.append(f"gray_{c}")
for c,name in [([.5,-.3,-.9],"brown"),([-.5,-.3,.1],"bluegray"),([1.3,.5,.2],"skin")]:
    images.append(np.broadcast_to(np.array(c)[:,None,None],(3,64,64)).copy()); names.append(name)
for sigma in [0,1,3,7]:
    for color in [False,True]:
        a=rng.normal(size=(3 if color else 1,64,64))
        if sigma: a=gaussian_filter(a,(0,sigma,sigma),mode="reflect")
        a=a/a.std()*.8
        a=np.clip(np.broadcast_to(a,(3,64,64)),-2,2)
        images.append(a.copy()); names.append(f"noise_sigma{sigma}_color{color}")
np.save("/work/probes0.npy",np.array(images,dtype=np.float32))
np.save("/work/probes0_names.npy",np.array(names))
print(names)
