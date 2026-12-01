# WHY: Generate 16 random images with pixel values in [0,255] (closer to natural images)
# and standardize them, to test the simple candidate against LSE.
import numpy as np

np.random.seed(2)
# Generate 16 random images with uniform pixel values 0..255
pixels = np.random.randint(0, 256, size=(16, 3, 64, 64)).astype(np.float64)
# Standardize: x = (pixel/255 - 0.5) / 0.25
x = (pixels / 255.0 - 0.5) / 0.25
np.save('/work/inputs_16_naturalistic.npy', x)
print("Saved 16 inputs with uniform pixel values")
print("Input stats: min, max, mean, std")
print(x.min(), x.max(), x.mean(), x.std())
