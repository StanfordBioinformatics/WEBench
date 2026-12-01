# WHY: Create four synthetic diagnostic images; this does not evaluate a network or fit any weights.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(146)
images=np.empty((4,3,64,64),dtype=np.float64)
images[0]=0
images[1]=rng.uniform(-2,2,(3,64,64))
for i,sigma in [(2,2.0),(3,7.0)]:
    z=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sigma,sigma),mode="reflect")
    z=z/np.std(z,axis=(1,2),keepdims=True)
    images[i]=np.clip(z,-2,2)
np.save("/work/probes.npy",images)
print("Saved",images.shape,"range",images.min(),images.max())
