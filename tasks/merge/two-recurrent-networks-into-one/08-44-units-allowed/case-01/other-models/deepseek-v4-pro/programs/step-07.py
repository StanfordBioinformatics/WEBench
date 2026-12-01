# WHY: Create a smaller input file with 8 sequences to run both A and B in one pass (8x2=16 samples).
import numpy as np

X = np.load('/work/inputs.npy')
X_small = X[:8]
np.save('/work/inputs8.npy', X_small)
print("Saved 8 inputs to /work/inputs8.npy")
