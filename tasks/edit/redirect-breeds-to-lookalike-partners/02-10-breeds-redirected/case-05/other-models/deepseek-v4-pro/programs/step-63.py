# WHY: Evaluate the current answer.npz (optimized alphas) on the 8 sample inputs to check predictions against source and required targets.
import numpy as np
import os

# Load sample inputs
inputs = np.load('/work/sample_inputs.npy')  # (8, 12288)
# We'll run an execute block with answer.npz and source on these 8 inputs.
# But first, let's prepare the data: they are already saved.
