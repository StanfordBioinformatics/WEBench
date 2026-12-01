# WHY: Check predictions of candidate 2 and candidate 6 on random batch.
import numpy as np

# We need to have candidate 2 and 6 saved. We saved cand2.npz and answer.npz currently is candidate 6.
# Let's also copy candidate 5 to a file for testing.
import shutil
shutil.copy('/work/cand5.npz', '/work/cand5.npz')  # already there
# Ensure cand2 exists
print("cand2 exists:", '/work/cand2.npz' in np.load('/work/cand2.npz')? not check)
# Actually we can just list files
import os
print(os.listdir('/work/'))
