# WHY: Generate random normal inputs to see which class wins on noise.
import numpy as np
np.random.seed(12345)
inputs = []
for i in range(16):
    img = np.random.randn(3, 64, 64).astype(np.float64).flatten().tolist()
    inputs.append(img)
np.save('/work/random_noise_inputs.npy', np.array(inputs, dtype=np.float64))
print("Saved 16 random noise inputs")
