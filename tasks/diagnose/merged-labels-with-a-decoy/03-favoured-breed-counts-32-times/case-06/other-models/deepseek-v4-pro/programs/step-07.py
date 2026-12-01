# WHY: Test the network on constant-colour inputs to see baseline responses.
import numpy as np
# Create 16 inputs: constant values from -2 to 2 in steps of 0.25? Actually 16 steps.
# We'll use execute, but first prepare the inputs array.
# Input shape: (N, 3, 64, 64) but the EXECUTE expects a list of flat inputs? 
# The spec says: "inputs": [[...], ...] or file. Each input is one [3,64,64] array given as 12,288 floats in C,H,W order.
# So we can create a list of 16 lists, each of length 12288.
vals = np.linspace(-2, 2, 16)
inputs = []
for v in vals:
    img = np.full((3, 64, 64), v, dtype=np.float64).flatten().tolist()
    inputs.append(img)
# Now we need to save to a file and call execute.
np.save('/work/const_inputs.npy', np.array(inputs, dtype=np.float64))
print("Saved", len(inputs), "inputs")
