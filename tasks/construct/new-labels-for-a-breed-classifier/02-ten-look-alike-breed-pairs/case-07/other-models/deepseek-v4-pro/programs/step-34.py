# WHY: Generate 5 random inputs with pixel values in [0,255] uniform to test candidates.
import numpy as np
np.random.seed(42)
pixels = np.random.randint(0, 256, size=(5, 3, 64, 64)).astype(np.float64)
x = (pixels / 255.0 - 0.5) / 0.25
np.save('/work/inputs5.npy', x)
print("Saved 5 inputs")
