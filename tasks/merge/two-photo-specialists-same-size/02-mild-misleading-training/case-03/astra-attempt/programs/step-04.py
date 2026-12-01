# WHY: Create synthetic diagnostic images for EXECUTE, without evaluating any network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng = np.random.default_rng(712)
images = np.zeros((8,3,64,64),dtype=np.float64)
images[1] = -2.0
images[2] = 2.0
images[3] = rng.uniform(-2,2,(3,64,64))
for i, sigma in [(4,2.0),(5,6.0)]:
    z = gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sigma,sigma))
    images[i] = np.clip(z / z.std() * 0.8,-2,2)
yy,xx = np.mgrid[-1:1:64j,-1:1:64j]
images[6] = np.stack([xx,yy,(xx+yy)/2])*1.7
images[7] = np.stack([np.sin(8*xx)*np.cos(5*yy),
                      np.sin(6*yy+xx),np.cos(7*xx-2*yy)])*1.5
np.save("/work/diagnostic.npy",images)
print("Saved",images.shape, "range",images.min(),images.max())
