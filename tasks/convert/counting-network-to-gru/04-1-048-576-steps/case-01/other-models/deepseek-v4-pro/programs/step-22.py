# WHY: Get unique values of unit 0 from pass_3 (1024 steps) to see spacing
import numpy as np

data = np.load('/work/pass_3.npz')
state = data['source__state'][0, :, 0]  # [1024]
unique = np.unique(state)
print("Unique count:", len(unique))
print("Values:", unique)
diffs = np.diff(unique)
print("Differences:", diffs)
print("All diffs same?", np.allclose(diffs, diffs[0]))
if not np.allclose(diffs, diffs[0]):
    print("Different diffs:", np.unique(diffs))
