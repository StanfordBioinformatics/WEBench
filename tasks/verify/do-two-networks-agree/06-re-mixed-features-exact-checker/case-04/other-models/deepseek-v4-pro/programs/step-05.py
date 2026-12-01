# WHY: Test a few random points to see if there is a large difference between A and B outputs.
import numpy as np

# Generate 8 random points in [-1,1]^16
rng = np.random.RandomState(42)
points = rng.uniform(-1, 1, (8, 16)).tolist()
# Use execute to run both networks on these points
# Since we can only use the EXECUTE tool (not a function call), we need to output the execute block.
# But we are in a Python block; we can't call execute directly. We'll need to use an execute action block.
# However, we can prepare the input file and then request an execute action.
# Save the points to a file, then in the next action use execute.
np.save('/work/test_inputs.npy', np.array(points))
print("Saved 8 test points to /work/test_inputs.npy")
print("Points shape:", np.array(points).shape)
