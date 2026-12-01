# WHY: Copy the average+log2 candidate to /work/answer.npz and run CHECK.
import numpy as np
import shutil

# Load the avg candidate
avg = np.load('/work/candidate_avg.npz')
print("Keys:", list(avg.keys()))
print("new_fc2_w shape:", avg['new_fc2_w'].shape, "dtype:", avg['new_fc2_w'].dtype)
print("new_fc2_b shape:", avg['new_fc2_b'].shape, "dtype:", avg['new_fc2_b'].dtype)

# Save as answer.npz
np.savez('/work/answer.npz', new_fc2_w=avg['new_fc2_w'], new_fc2_b=avg['new_fc2_b'])
print("Saved /work/answer.npz")
