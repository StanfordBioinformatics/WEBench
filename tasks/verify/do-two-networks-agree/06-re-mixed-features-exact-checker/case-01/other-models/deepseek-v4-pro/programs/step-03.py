# WHY: Sample random points to see if networks A and B give different outputs.
import numpy as np
import json

# Generate 8 random points in [-1, 1]^16
rng = np.random.default_rng(42)
points = rng.uniform(-1, 1, (8, 16))

# Write to file
np.save('/work/random_points.npy', points)

# We'll use EXECUTE to run both networks on these points.
# But EXECUTE is called via a function? Actually, the user says we have EXECUTE as a tool.
# In the instructions: "EXECUTE ... You have 50 passes. One call is one pass."
# So we need to output an execute block? Actually, the format is:
# 
