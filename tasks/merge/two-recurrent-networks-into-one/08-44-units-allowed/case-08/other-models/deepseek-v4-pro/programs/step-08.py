# WHY: Run source networks A and B on generated sequences to analyze their states and outputs
import numpy as np

# Load the generated sequences
inputs = np.load('/work/inputs.npy')
print("Inputs shape:", inputs.shape)

# We'll run A and B using EXECUTE.
# First, let's write a script that we can call? Actually, we need to use the execute function.
# But we are in a Python block; we can't call execute from here. We need to use the 
