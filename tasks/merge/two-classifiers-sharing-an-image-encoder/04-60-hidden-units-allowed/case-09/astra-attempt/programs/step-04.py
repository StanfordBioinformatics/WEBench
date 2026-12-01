# WHY: Prepare deterministic validation inputs; no network is evaluated or fitted here.
import numpy as np
images = np.zeros((5, 3, 64, 64), dtype=np.float32)
images[1] = -2.0
images[2] = 2.0
axis = np.linspace(-2, 2, 64, dtype=np.float32)
images[3, 0] = axis[None, :]
images[3, 1] = axis[:, None]
images[3, 2] = (axis[:, None] + axis[None, :]) / 2
images[4] = np.random.default_rng(814).uniform(-2, 2, (3, 64, 64)).astype(np.float32)
np.save("/work/validation_images.npy", images)
print("Saved", images.shape, "synthetic validation inputs.")
