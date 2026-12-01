# WHY: Run source on random inputs to inspect h and logits
import numpy as np

# Generate 16 random inputs in standardized space
np.random.seed(42)
inputs = np.random.uniform(-1, 1, size=(16, 3, 64, 64)).astype(np.float32) * 2  # scale to [-2,2] maybe
# Actually the standardisation: x = (pixel/255 - 0.5)/0.25. Pixels in [0,255] -> x in [-2, 2]. So typical range is [-2,2].
inputs = inputs.reshape(16, 3*64*64)

# We need to write inputs to a file and then use EXECUTE.
# But we can just include them inline? The execute command accepts "inputs": [[...], ...]
# Let's save to npy and use file.
np.save('/work/random_inputs.npy', inputs)
print("Saved random inputs shape:", inputs.shape)
