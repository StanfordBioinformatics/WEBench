# WHY: Check max state for rand_2
import numpy as np
data = np.load('/work/pass_8.npz')
print("Max:", data['source__state'].max())
