# WHY: Run the source network on a zero input (all pixels 0, which becomes x = -2) to see typical logit and h scales.
import numpy as np

# We'll create an input array of shape (3,64,64) with all zeros.
# The input is standardized: x = (pixel/255 - 0.5)/0.25. For pixel=0, x = (0 - 0.5)/0.25 = -2.0.
# So we can just pass -2.0 for all pixels? Or we need to pass the raw pixels? The task says: "Input x: one 64x64 RGB photograph as an array [3,64,64] in standardised pixel space, x = (pixel/255 - 0.5)/0.25". So the input to the network is already standardized. So we should provide values in that standardized space. For zero image in pixel space, x = -2.0 everywhere.
# But we can also try other constant values.
# Let's prepare an input array with all -2.0, flattened C,H,W order.
x = np.full((3*64*64,), -2.0, dtype=np.float32)
# We need to save it as .npy and then use EXECUTE with file input.
np.save('/work/zero_input.npy', x)
print("Saved zero_input.npy")
