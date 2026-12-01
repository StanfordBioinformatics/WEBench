# WHY: Split the 32 random inputs into two sets of 16 for execution.
import numpy as np
rand32 = np.load('/work/random32b.npy')
inputs_a = rand32[:16]
inputs_b = rand32[16:32]
np.save('/work/random32b_a.npy', inputs_a)
np.save('/work/random32b_b.npy', inputs_b)
print("Saved two sets of 16 inputs")
