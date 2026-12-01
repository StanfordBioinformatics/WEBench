# WHY: generate 16 new random uniform inputs for more thorough testing of candidates
import numpy as np

np.random.seed(12345)
pixels = np.random.randint(0, 256, size=(16, 3, 64, 64)).astype(np.float64)
x = (pixels / 255.0 - 0.5) / 0.25
np.save('/work/uniform16.npy', x)
print("Saved uniform16.npy, shape:", x.shape)
