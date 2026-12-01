# WHY: Generate procedural diagnostic images only; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(3801)
images=np.zeros((4,3,64,64),dtype=np.float64)
images[1]=rng.uniform(-2,2,(3,64,64))
smooth=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,5,5))
images[2]=np.clip(smooth/(smooth.std(axis=(1,2),keepdims=True)+1e-12),-2,2)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images[3]=np.array([1.8*np.sin(5*xx)*np.cos(3*yy),1.5*np.cos(4*xx+yy),1.8*np.sin(6*yy-xx)])
np.save("/work/probes.npy",images)
print("Saved",images.shape,"range",images.min(),images.max())
