# WHY: Copy the chosen candidate (corrected OptApprox) to /work/answer.npz and run CHECK.
import numpy as np
import shutil
shutil.copy('/work/answer_opt_approx2.npz', '/work/answer.npz')
print("Copied answer_opt_approx2.npz to /work/answer.npz")
# Verify the contents
data = np.load('/work/answer.npz')
print("Keys:", list(data.keys()))
print("new_fc2_w shape:", data['new_fc2_w'].shape, "dtype:", data['new_fc2_w'].dtype)
print("new_fc2_b shape:", data['new_fc2_b'].shape, "dtype:", data['new_fc2_b'].dtype)
# Check max magnitude
print("max abs w:", np.max(np.abs(data['new_fc2_w'])))
print("max abs b:", np.max(np.abs(data['new_fc2_b'])))
