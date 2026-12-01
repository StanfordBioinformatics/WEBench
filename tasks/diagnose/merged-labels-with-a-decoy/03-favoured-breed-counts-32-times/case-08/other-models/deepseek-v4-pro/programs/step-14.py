# WHY: Create zero input (mid-gray image) to test network bias.
import numpy as np
zero = np.zeros((1, 3*64*64), dtype=np.float32)
np.save('/work/zero_input.npy', zero)
print("Zero input saved")
