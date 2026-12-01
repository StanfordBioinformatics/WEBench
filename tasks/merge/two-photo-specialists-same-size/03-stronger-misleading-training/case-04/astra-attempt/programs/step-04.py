# WHY: Create diagnostic synthetic inputs; this does not run a network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng = np.random.default_rng(8301)
x = np.zeros((5,3,64,64), dtype=np.float64)
x[1] = -2
x[2] = 2
x[3] = rng.uniform(-2,2,(3,64,64))
smooth = gaussian_filter(rng.normal(size=(3,64,64)), sigma=(0,6,6))
x[4] = 1.8*smooth/max(abs(smooth.min()),abs(smooth.max()))
np.save("/work/diagnostic_inputs.npy",x)
print("Saved",x.shape,"range",x.min(),x.max())
