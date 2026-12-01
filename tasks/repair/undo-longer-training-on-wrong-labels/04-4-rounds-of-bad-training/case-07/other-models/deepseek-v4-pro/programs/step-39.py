# WHY: generate more realistic random inputs (uniform pixels) to test candidates
import numpy as np

np.random.seed(42)
# Generate images with pixel values in [0,255] then standardize
pixels = np.random.randint(0, 256, size=(16, 3, 64, 64)).astype(np.float64)
# standardize: (pixel/255 - 0.5) / 0.25
x = (pixels / 255.0 - 0.5) / 0.25
np.save('/work/uniform_inputs.npy', x)
print("Saved uniform_inputs.npy, shape:", x.shape)
print("Input stats: min", x.min(), "max", x.max(), "mean", x.mean(), "std", x.std())
