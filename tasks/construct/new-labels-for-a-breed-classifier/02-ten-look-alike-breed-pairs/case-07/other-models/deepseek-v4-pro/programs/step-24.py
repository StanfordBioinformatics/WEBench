# WHY: Run the source network on a zero input to get a representative h for linearization.
import numpy as np

# Create a single zero input (standardized space)
x_zero = np.zeros((1, 3, 64, 64), dtype=np.float64)
np.save('/work/zero_input.npy', x_zero)
print("Saved zero input")
