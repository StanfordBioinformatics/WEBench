# WHY: Create a zero input and run source to get h0 (neutral point).
import numpy as np

# Zero input: all zeros (standardized space, corresponds to pixel=127.5)
zero_input = np.zeros((1, 3, 64, 64), dtype=np.float64).reshape(1, -1)
np.save('/work/zero_input.npy', zero_input)
print("Saved zero input.")
