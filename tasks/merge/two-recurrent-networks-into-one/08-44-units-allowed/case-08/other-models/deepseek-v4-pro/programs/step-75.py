# WHY: Test multiple candidates with different K_A/K_B splits on inputs.npy and inputs2.npy to find the best split.
import numpy as np
import os

# We'll execute several candidates in one pass. Each candidate on 8 inputs uses 8 samples.
# We can test up to 2 candidates per pass (16 samples).
# Let's first test cand_25_19, cand_26_18, cand_27_17, cand_28_16, cand_29_15, cand_30_14.
# We'll do 3 passes: each with 2 candidates on inputs.npy.

# But we also need to test on inputs2.npy for validation. Let's test the best candidates on both.

# First, let's check which cand files exist
cand_files = sorted([f for f in os.listdir('/work') if f.startswith('cand_') and f.endswith('.npz')])
print("Available candidates:", cand_files)
