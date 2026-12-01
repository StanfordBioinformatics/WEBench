# WHY: Generate fixed synthetic smoke-test images, without running any network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(20260717)
images=np.empty((5,3,64,64),dtype=np.float32)
images[0]=0
images[1]=-2
images[2]=2
images[3]=rng.uniform(-2,2,size=(3,64,64))
smooth=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,5,5))
smooth=smooth/np.max(np.abs(smooth))*2
images[4]=smooth
np.save("/work/smoke_images.npy",images)
print("Saved",images.shape,"range",float(images.min()),float(images.max()))
