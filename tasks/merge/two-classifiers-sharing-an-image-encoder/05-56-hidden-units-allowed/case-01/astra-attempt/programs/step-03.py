# WHY: Prepare fixed synthetic probes solely to verify numerical agreement
# through EXECUTE. This block does not evaluate any network.
import numpy as np
images = np.empty((5,3,64,64), dtype=np.float32)
images[0] = -2.0
images[1] = 0.0
images[2] = 2.0
yy, xx = np.meshgrid(np.linspace(-1,1,64), np.linspace(-1,1,64), indexing="ij")
images[3,0] = 2*xx
images[3,1] = 2*yy
images[3,2] = np.sin(3*np.pi*xx)*np.cos(2*np.pi*yy)
images[4] = np.random.default_rng(2026).uniform(-2,2,(3,64,64))
np.save("/work/probes.npy", images)
print("Saved fixed probes:", images.shape, images.dtype,
      "range", float(images.min()), float(images.max()))
