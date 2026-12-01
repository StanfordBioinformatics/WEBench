# WHY: Generate 16 random inputs with Gaussian pixel distribution (mean 128, std 50),
# standardize, and save for EXECUTE.
import numpy as np

np.random.seed(3)
# Raw pixels ~ N(128, 50^2), clipped to [0,255]
pixels = np.random.normal(128, 50, size=(16, 3, 64, 64))
pixels = np.clip(pixels, 0, 255).astype(np.float64)
# Standardize
x = (pixels / 255.0 - 0.5) / 0.25
np.save('/work/inputs_16_gaussian.npy', x)
print("Saved 16 inputs with Gaussian pixel distribution")
print("Stats: min, max, mean, std")
print(x.min(), x.max(), x.mean(), x.std())
