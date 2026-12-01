# WHY: Create fixed synthetic diagnostic inputs, without evaluating any network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(37)
images=[]
images.append(np.zeros((3,64,64)))
images.append(rng.uniform(-2,2,(3,64,64)))
for sigma in [1.0,3.0,8.0]:
    z=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sigma,sigma))
    z=z/(z.std()+1e-12)
    images.append(np.clip(z,-2,2))
y,x=np.mgrid[-1:1:64j,-1:1:64j]
images.append(np.stack([1.5*x,1.5*y,np.sin(5*x)*np.cos(4*y)]))
np.save("/work/probes.npy",np.asarray(images,dtype=np.float32))
print("Saved",np.asarray(images).shape)
