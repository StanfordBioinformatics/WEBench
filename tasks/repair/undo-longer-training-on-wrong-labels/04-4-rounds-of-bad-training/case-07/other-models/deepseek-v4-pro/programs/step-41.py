# WHY: extract first 8 of uniform_inputs for testing
import numpy as np
data = np.load('/work/uniform_inputs.npy')
np.save('/work/uniform8.npy', data[:8])
print("Saved 8 uniform inputs")
