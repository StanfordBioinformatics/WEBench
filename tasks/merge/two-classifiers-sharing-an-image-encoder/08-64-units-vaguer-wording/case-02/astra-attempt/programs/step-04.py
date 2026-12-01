# WHY: Generate fixed synthetic test inputs; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter

rng = np.random.default_rng(4821)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1] = rng.uniform(-2, 2, size=(3,64,64))
yy, xx = np.meshgrid(np.linspace(-1,1,64),
                     np.linspace(-1,1,64), indexing="ij")
images[2] = np.stack((2*xx, 2*yy, xx-yy))
checker = 2*((np.indices((64,64)).sum(axis=0)//4) % 2)-1
images[3] = np.stack((2*checker, -2*checker, checker))
smooth = gaussian_filter(rng.normal(size=(3,64,64)), sigma=(0,4,4))
images[4] = np.clip(smooth / np.std(smooth), -2, 2)
assert np.isfinite(images).all() and np.max(np.abs(images)) <= 2
np.save("/work/sanity_images.npy", images)
print("Saved", images.shape, "synthetic inputs.")
