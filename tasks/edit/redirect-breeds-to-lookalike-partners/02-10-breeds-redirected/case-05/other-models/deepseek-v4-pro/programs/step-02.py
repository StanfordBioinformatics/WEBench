# WHY: Run the source network on a few simple inputs to observe the typical range of fc1 activations h and logits.
# We'll use zero input, one input, and a few random normal inputs.
import numpy as np
import os

# Create a directory for our inputs
os.makedirs('/work', exist_ok=True)

# Input shape: (3,64,64) flattened in C,H,W order: 3*64*64 = 12288
# Standardised pixel space: x = (pixel/255 - 0.5)/0.25. So pixel values 0..255 map to -2..2.
# For a zero image (all pixels 0): x = (0/255 - 0.5)/0.25 = -2.
# For a 255 image: x = (255/255 - 0.5)/0.25 = (1-0.5)/0.25 = 2.
# For a mid-gray 127.5: x = (127.5/255 - 0.5)/0.25 = (0.5-0.5)/0.25 = 0.
# Let's create a few inputs: all -2 (black), all 0 (gray), all 2 (white), and some random uniform in [-2,2].
inputs = []
inputs.append(np.full(12288, -2.0))  # black
inputs.append(np.full(12288, 0.0))    # gray
inputs.append(np.full(12288, 2.0))    # white
# Random uniform in [-2,2]
np.random.seed(0)
for i in range(5):
    inputs.append(np.random.uniform(-2, 2, 12288))
inputs = np.array(inputs)  # shape (8, 12288)
np.save('/work/sample_inputs.npy', inputs)
print("Saved 8 sample inputs to /work/sample_inputs.npy")
