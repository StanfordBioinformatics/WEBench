# WHY: Create four diagnostic images for EXECUTE, without evaluating any network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng = np.random.default_rng(271828)
images = np.zeros((4,3,64,64),dtype=np.float32)
images[1] = rng.uniform(-2,2,(3,64,64))
smooth = gaussian_filter(rng.normal(size=(3,64,64)), sigma=(0,6,6))
images[2] = np.clip(smooth / smooth.std() * .8, -2, 2)
yy,xx = np.mgrid[-1:1:64j,-1:1:64j]
images[3] = np.stack([1.3*xx, 1.3*yy, .8*np.sin(6*xx)*np.cos(5*yy)])
np.save("/work/probes.npy", images)
print("Saved /work/probes.npy", images.shape)
