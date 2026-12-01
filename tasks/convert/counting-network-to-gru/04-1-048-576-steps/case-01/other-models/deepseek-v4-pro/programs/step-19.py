# WHY: Load pass_3 and check the maximum value of unit 32 over 1024 steps
import numpy as np

data = np.load('/work/pass_3.npz')
state = data['source__state']  # [1, 1024, 48]
print("State shape:", state.shape)
unit32 = state[0, :, 32]
print("Unit 32 min:", unit32.min(), "max:", unit32.max())
print("First 20 values:", unit32[:20])
print("Last 20 values:", unit32[-20:])
# Also check if it ever decreases
diffs = np.diff(unit32)
print("Differences min:", diffs.min(), "max:", diffs.max())
print("Number of positive diffs:", np.sum(diffs > 0))
print("Number of zero diffs:", np.sum(diffs == 0))
print("Number of negative diffs:", np.sum(diffs < 0))
