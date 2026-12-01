# WHY: Generate 16 random inputs in the standardized pixel space to test candidates later.
import numpy as np

# Input shape: flattened C,H,W with C=3, H=64, W=64
# Standardized pixel: x = (pixel/255 - 0.5)/0.25, so x in [-2, 2] for pixel in [0,255]
# We'll sample uniformly in [-2, 2] as a rough proxy for natural images? Actually natural images may not be uniform.
# But for testing the network's response, uniform random might be okay.
# Alternatively, we could use Gaussian noise, but uniform is within the typical range.
np.random.seed(42)
inputs = np.random.uniform(-2, 2, size=(16, 3, 64, 64)).astype(np.float32)
# Flatten to (16, 12288) for the execute block? The execute block expects "inputs": [[...], ...] or a file.
# The task says: "Inputs: one [3,64,64] image ... given as 12,288 floats in C,H,W order"
# So we need to flatten each image.
inputs_flat = inputs.reshape(16, -1)
# Save as .npy
np.save('/work/random_inputs.npy', inputs_flat)
print("Saved 16 random inputs to /work/random_inputs.npy, shape:", inputs_flat.shape)
