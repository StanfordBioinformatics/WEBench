# WHY: Load random inputs, take first 16, save to file.
import numpy as np
X = np.load('/work/random_inputs.npy')
print("Shape:", X.shape)
np.save('/work/inputs_16.npy', X[:16].astype(np.float32))
print("Saved 16 inputs")
