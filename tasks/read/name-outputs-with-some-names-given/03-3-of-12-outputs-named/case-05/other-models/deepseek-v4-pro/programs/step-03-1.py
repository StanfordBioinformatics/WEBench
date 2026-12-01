# WHY: Use EXECUTE to run the network on a few simple inputs to see logits.
# We'll create an input of all zeros (gray image).
import numpy as np
import json

# Create input: shape (3,64,64) flattened C,H,W
x_zero = np.zeros(3*64*64, dtype=np.float64).tolist()
x_one = np.ones(3*64*64, dtype=np.float64).tolist()
x_rand = np.random.randn(3*64*64).astype(np.float64).tolist()

# Prepare the EXECUTE command as a dictionary to print
# We need to output the command in the required format.
# The execute block is a code block that calls the EXECUTE function? 
# Actually, the instruction says: 
