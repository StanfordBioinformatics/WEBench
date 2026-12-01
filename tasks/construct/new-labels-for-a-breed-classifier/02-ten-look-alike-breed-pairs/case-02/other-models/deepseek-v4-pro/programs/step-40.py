# WHY: Generate 32 more random inputs with a different seed to get diverse source predictions.
import numpy as np
np.random.seed(456)
inputs = np.random.uniform(-2, 2, size=(32, 3, 64, 64)).astype(np.float32)
inputs_flat = inputs.reshape(32, -1)
np.save('/work/random32b.npy', inputs_flat)
print("Saved 32 random inputs to /work/random32b.npy")
