# WHY: extract first 4 of uniform8 for testing
import numpy as np
data = np.load('/work/uniform8.npy')
np.save('/work/uniform4.npy', data[:4])
print("Saved uniform4.npy")
