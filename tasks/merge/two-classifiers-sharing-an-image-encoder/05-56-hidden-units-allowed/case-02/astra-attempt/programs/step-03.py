# WHY: Prepare five synthetic images solely to verify the fixed algebraic construction through EXECUTE.
import numpy as np
rng = np.random.default_rng(173)
images = np.empty((5,3,64,64), dtype=np.float32)
images[0] = 0.0
images[1] = -2.0
images[2] = 2.0
images[3] = rng.uniform(-2.0, 2.0, size=(3,64,64)).astype(np.float32)
y, x = np.mgrid[0:64,0:64]
images[4,0] = 2.0*np.sin(2*np.pi*x/32)
images[4,1] = 2.0*np.cos(2*np.pi*y/24)
images[4,2] = 2.0*np.sin(2*np.pi*(x+y)/48)
np.save("/work/sanity_images.npy", images)
print("Saved", images.shape, "range", images.min(), images.max())
