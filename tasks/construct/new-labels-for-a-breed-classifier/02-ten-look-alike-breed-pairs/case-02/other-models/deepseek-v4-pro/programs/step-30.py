# WHY: Prepare a small subset of random inputs for quick candidate evaluation.
import numpy as np
# Load first 4 inputs from random32
rand32 = np.load('/work/random32.npy')
inputs_4 = rand32[:4]
np.save('/work/random4.npy', inputs_4)
print("Saved 4 inputs to /work/random4.npy")
