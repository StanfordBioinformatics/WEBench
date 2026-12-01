# WHY: Generate points varying x3 to find max difference.
import numpy as np
pts = np.zeros((8, 16))
pts[:, 2] = np.linspace(-1, 1, 8)  # x3 varies
np.save('/work/line_x3.npy', pts)
print("Line x3 saved.")
