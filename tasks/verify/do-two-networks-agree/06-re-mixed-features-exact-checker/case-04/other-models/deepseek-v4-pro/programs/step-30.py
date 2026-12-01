# WHY: Generate points on the diagonal x_i = t for various t to see if difference grows.
import numpy as np
ts = np.linspace(-1, 1, 16)
pts = np.array([[t]*16 for t in ts])
np.save('/work/diag.npy', pts)
print("Diagonal points saved.")
