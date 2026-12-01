# WHY: Create simple test inputs (all zeros, all ones, all negative ones) to see the source network outputs.
import numpy as np

# Input is 12288 numbers (3*64*64)
inputs = np.zeros((3, 12288), dtype=np.float64)
inputs[0] = 0.0
inputs[1] = 1.0
inputs[2] = -1.0
np.save('/work/simple_inputs.npy', inputs)
print("Saved 3 simple inputs")
